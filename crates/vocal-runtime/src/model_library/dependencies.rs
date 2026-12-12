//! Dependency aware voice preparation.
//!
//! A voice VFRM contains the Synth weights and may optionally contain the two
//! acoustic models.  This module resolves those components without making the
//! engine backends know where shared files came from.  Missing shared models
//! are downloaded only after the caller explicitly opts in, then bound into a
//! derived complete VFRM in the local model cache.

use super::{
    LibraryError, LibraryResult, ModelProvider, RemoteFile, RemoteRepository, check_cancel, client,
    default_library_directory, download::download, provider,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, atomic::AtomicBool},
    time::Instant,
};

pub const SHARED_REPOSITORY: &str = "MosRat/vfrm-models";
const HUBERT_FILE: &str = "shared/hubert.vfrm";
const RMVPE_FILE: &str = "shared/rmvpe.vfrm";
const HUBERT_SIZE: u64 = 378_427_648;
const RMVPE_SIZE: u64 = 362_064_656;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum DependencyPhase {
    #[default]
    Idle,
    Inspecting,
    NeedsConsent,
    Queued,
    Listing,
    Downloading,
    Binding,
    Ready,
    Cancelling,
    Cancelled,
    Failed,
}

impl DependencyPhase {
    pub fn is_active(self) -> bool {
        matches!(
            self,
            Self::Inspecting
                | Self::Queued
                | Self::Listing
                | Self::Downloading
                | Self::Binding
                | Self::Cancelling
        )
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcousticDependencyStatus {
    pub kind: String,
    pub present: bool,
    pub path: Option<PathBuf>,
    pub size_bytes: u64,
    pub expected_size_bytes: Option<u64>,
    pub source: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDependencyStatus {
    pub job_id: u64,
    pub revision: u64,
    pub phase: DependencyPhase,
    pub message: String,
    pub model_path: Option<PathBuf>,
    pub resolved_model_path: Option<PathBuf>,
    pub hubert: AcousticDependencyStatus,
    pub rmvpe: AcousticDependencyStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub elapsed_ms: u64,
    pub complete: bool,
    pub error: Option<LibraryError>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelDependencyRequest {
    pub model_path: PathBuf,
    #[serde(default)]
    pub library_directory: Option<PathBuf>,
    #[serde(default)]
    pub cache_directory: Option<PathBuf>,
    #[serde(default)]
    pub allow_download: bool,
    #[serde(default)]
    pub hubert_source: Option<PathBuf>,
    #[serde(default)]
    pub rmvpe_source: Option<PathBuf>,
}

#[derive(Clone)]
pub struct DependencyManager {
    state: Arc<Mutex<DependencyState>>,
    listener: Arc<dyn Fn(ModelDependencyStatus) + Send + Sync>,
}

struct DependencyState {
    status: ModelDependencyStatus,
    cancel: Arc<AtomicBool>,
    started: Instant,
}

impl DependencyState {
    fn changed(&mut self) -> ModelDependencyStatus {
        self.status.revision = self.status.revision.saturating_add(1);
        self.status.elapsed_ms =
            self.started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        self.status.clone()
    }
}

impl DependencyManager {
    pub fn new(listener: impl Fn(ModelDependencyStatus) + Send + Sync + 'static) -> Self {
        Self {
            state: Arc::new(Mutex::new(DependencyState {
                status: ModelDependencyStatus::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                started: Instant::now(),
            })),
            listener: Arc::new(listener),
        }
    }

    pub fn status(&self) -> ModelDependencyStatus {
        self.state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .status
            .clone()
    }

    pub fn inspect(
        &self,
        request: &ModelDependencyRequest,
    ) -> LibraryResult<ModelDependencyStatus> {
        let status = inspect_dependencies(request)?;
        self.publish(status.clone());
        Ok(status)
    }

    pub fn start(&self, request: ModelDependencyRequest) -> LibraryResult<ModelDependencyStatus> {
        if self.status().phase.is_active() {
            return Err(LibraryError::new(
                "busy",
                "A model dependency operation is already running",
            ));
        }
        let initial = inspect_dependencies(&request)?;
        if initial.phase == DependencyPhase::Ready {
            self.publish(initial.clone());
            return Ok(initial);
        }
        let has_local_sources = request.hubert_source.is_some() && request.rmvpe_source.is_some();
        if initial.phase == DependencyPhase::NeedsConsent
            && !request.allow_download
            && !has_local_sources
        {
            self.publish(initial.clone());
            return Ok(initial);
        }
        let (status, cancel) = {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            if state.status.phase.is_active() {
                return Err(LibraryError::new(
                    "busy",
                    "A model dependency operation is already running",
                ));
            }
            state.cancel = Arc::new(AtomicBool::new(false));
            state.started = Instant::now();
            state.status = ModelDependencyStatus {
                job_id: state.status.job_id.saturating_add(1),
                revision: 1,
                phase: DependencyPhase::Queued,
                message: "Preparing shared acoustic models".into(),
                model_path: Some(request.model_path.clone()),
                hubert: initial.hubert.clone(),
                rmvpe: initial.rmvpe.clone(),
                ..Default::default()
            };
            (state.status.clone(), state.cancel.clone())
        };
        self.publish(status.clone());
        let service = self.clone();
        let job_id = status.job_id;
        let spawn = std::thread::Builder::new()
            .name("model-dependencies".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    execute(
                        &request,
                        &cancel,
                        &mut |phase, message, h, r, downloaded, total| {
                            check_cancel(&cancel)?;
                            service.update(job_id, |state| {
                                state.phase = phase;
                                state.message = message;
                                state.hubert = h;
                                state.rmvpe = r;
                                state.downloaded_bytes = downloaded;
                                state.total_bytes = total;
                            });
                            Ok(())
                        },
                    )
                }))
                .unwrap_or_else(|_| {
                    Err(LibraryError::new(
                        "internal",
                        "Model dependency preparation failed unexpectedly",
                    ))
                });
                crate::memory::collect_idle();
                service.update(job_id, |state| match result {
                    Ok((resolved, h, r)) => {
                        state.phase = DependencyPhase::Ready;
                        state.message = "Model dependencies are ready".into();
                        state.resolved_model_path = Some(resolved);
                        state.hubert = h;
                        state.rmvpe = r;
                        state.complete = true;
                        state.error = None;
                    }
                    Err(error) => {
                        state.phase = if error.code == "cancelled" {
                            DependencyPhase::Cancelled
                        } else {
                            DependencyPhase::Failed
                        };
                        state.message = error.message.clone();
                        state.error = Some(error);
                    }
                });
            });
        if let Err(error) = spawn {
            let err = LibraryError::new("internal", error.to_string());
            self.update(job_id, |state| {
                state.phase = DependencyPhase::Failed;
                state.message = err.message.clone();
                state.error = Some(err.clone());
            });
            return Err(err);
        }
        Ok(self.status())
    }

    pub fn cancel(&self, job_id: u64) -> LibraryResult<ModelDependencyStatus> {
        let status = {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            if state.status.job_id != job_id {
                return Err(LibraryError::new(
                    "staleJob",
                    "This dependency operation is no longer current",
                ));
            }
            if !state.status.phase.is_active() || state.status.phase == DependencyPhase::Cancelling
            {
                return Ok(state.status.clone());
            }
            // Publish intent and phase under the same lock as worker completion.
            state
                .cancel
                .store(true, std::sync::atomic::Ordering::Release);
            state.status.phase = DependencyPhase::Cancelling;
            state.status.message = "Cancelling dependency preparation".into();
            state.changed()
        };
        self.publish(status.clone());
        Ok(status)
    }

    fn publish(&self, status: ModelDependencyStatus) {
        (self.listener)(status);
    }

    fn update(&self, job_id: u64, change: impl FnOnce(&mut ModelDependencyStatus)) {
        let status = {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            if state.status.job_id != job_id || !state.status.phase.is_active() {
                return;
            }
            if state.status.phase == DependencyPhase::Cancelling {
                // Progress may have passed its cancellation check before cancel won.
                let mut next = state.status.clone();
                change(&mut next);
                if next.phase.is_active() {
                    return;
                }
                state.status = next;
            } else {
                change(&mut state.status);
            }
            state.changed()
        };
        self.publish(status);
    }
}

pub fn inspect_dependencies(
    request: &ModelDependencyRequest,
) -> LibraryResult<ModelDependencyStatus> {
    let model = vocal_model::resolve_model_path(&request.model_path)?;
    let inspection = vocal_model::inspect_model_artifact(&model)?;
    if !inspection.components.synth.present {
        return Err(LibraryError::new(
            "invalidModel",
            "Selected artifact has no Synth weights",
        ));
    }
    let root = request
        .cache_directory
        .clone()
        .unwrap_or_else(default_library_directory);
    let shared = shared_status(&root);
    let complete = inspection.components.automatic_tensor_rt;
    let bound = complete
        .then(|| model.clone())
        .or_else(|| bound_model_path(&model, &shared, &root).filter(|path| valid_complete(path)));
    let phase = if bound.is_some() {
        DependencyPhase::Ready
    } else if shared.0.present && shared.1.present {
        DependencyPhase::Binding
    } else {
        DependencyPhase::NeedsConsent
    };
    let ready = bound.is_some();
    Ok(ModelDependencyStatus {
        phase,
        message: if bound.is_some() {
            "Model dependencies are ready".into()
        } else if shared.0.present && shared.1.present {
            "Shared acoustic models are available; bind them to this voice".into()
        } else {
            "HuBERT and RMVPE are required for this voice model".into()
        },
        model_path: Some(model),
        resolved_model_path: bound,
        hubert: shared.0,
        rmvpe: shared.1,
        complete: ready,
        ..Default::default()
    })
}

type Progress<'a> = &'a mut dyn FnMut(
    DependencyPhase,
    String,
    AcousticDependencyStatus,
    AcousticDependencyStatus,
    u64,
    Option<u64>,
) -> LibraryResult<()>;

fn execute(
    request: &ModelDependencyRequest,
    cancel: &AtomicBool,
    progress: Progress<'_>,
) -> LibraryResult<(PathBuf, AcousticDependencyStatus, AcousticDependencyStatus)> {
    let model = vocal_model::resolve_model_path(&request.model_path)?;
    let inspection = vocal_model::inspect_model_artifact(&model)?;
    if inspection.components.automatic_tensor_rt {
        let shared = shared_status(
            &request
                .cache_directory
                .clone()
                .unwrap_or_else(default_library_directory),
        );
        return Ok((model, shared.0, shared.1));
    }
    check_cancel(cancel)?;
    let root = request
        .cache_directory
        .clone()
        .unwrap_or_else(default_library_directory);
    let shared_root = root.join("shared");
    fs::create_dir_all(&shared_root)?;
    let mut h = request
        .hubert_source
        .clone()
        .map(validate_hubert)
        .transpose()?
        .or_else(|| local_shared(&shared_root, "hubert"));
    let mut r = request
        .rmvpe_source
        .clone()
        .map(validate_rmvpe)
        .transpose()?
        .or_else(|| local_shared(&shared_root, "rmvpe"));
    if h.is_none() || r.is_none() {
        progress(
            DependencyPhase::Listing,
            "Resolving the public shared model registry".into(),
            dependency_status("hubert", h.clone(), None),
            dependency_status("rmvpe", r.clone(), None),
            0,
            None,
        )?;
        let catalog = provider::list_cached_with_client(
            &client()?,
            RemoteRepository {
                provider: ModelProvider::ModelScope,
                repository: SHARED_REPOSITORY.into(),
                revision: Some("master".into()),
            },
            &root.join("catalog-cache"),
            std::time::Duration::from_secs(6 * 60 * 60),
        )?;
        let find = |path: &str| {
            catalog
                .files
                .iter()
                .find(|file| file.path == path)
                .cloned()
                .ok_or_else(|| {
                    LibraryError::new(
                        "notFound",
                        format!("Shared model is missing from registry: {path}"),
                    )
                })
        };
        if h.is_none() {
            let entry = find(HUBERT_FILE)?;
            let path = download_shared(
                &entry,
                &catalog.repository,
                &shared_root,
                cancel,
                progress,
                h.clone(),
                r.clone(),
            )?;
            h = Some(path);
        }
        if r.is_none() {
            let entry = find(RMVPE_FILE)?;
            let path = download_shared(
                &entry,
                &catalog.repository,
                &shared_root,
                cancel,
                progress,
                h.clone(),
                r.clone(),
            )?;
            r = Some(path);
        }
    }
    let h = h.ok_or_else(|| LibraryError::new("acoustic", "HuBERT source is unavailable"))?;
    let r = r.ok_or_else(|| LibraryError::new("acoustic", "RMVPE source is unavailable"))?;
    let hs = dependency_status("hubert", Some(h.clone()), None);
    let rs = dependency_status("rmvpe", Some(r.clone()), None);
    progress(
        DependencyPhase::Binding,
        "Binding shared acoustic models to the voice".into(),
        hs.clone(),
        rs.clone(),
        0,
        None,
    )?;
    check_cancel(cancel)?;
    fs::create_dir_all(root.join("bound"))?;
    let output = bound_model_path(&model, &(hs.clone(), rs.clone()), &root)
        .ok_or_else(|| LibraryError::new("cache", "Could not create a stable bound model path"))?;
    if !valid_complete(&output) {
        static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let temp = output.with_extension(format!(
            "tmp-{}-{}.vfrm",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let write_result = (|| -> LibraryResult<()> {
            vocal_model::bundle_rvc_cache(&model, &h, &r, &temp)?;
            fs::rename(&temp, &output)?;
            Ok(())
        })();
        if write_result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        write_result?;
    }
    Ok((output, hs, rs))
}

fn download_shared(
    entry: &RemoteFile,
    repository: &RemoteRepository,
    shared_root: &Path,
    cancel: &AtomicBool,
    progress: Progress<'_>,
    h: Option<PathBuf>,
    r: Option<PathBuf>,
) -> LibraryResult<PathBuf> {
    let cache = shared_root.join(".downloads");
    let h_status = dependency_status("hubert", h, None);
    let r_status = dependency_status("rmvpe", r, None);
    let downloaded = download(
        &client()?,
        repository,
        entry,
        &cache,
        cancel,
        &mut |bytes, total| {
            let _ = progress(
                DependencyPhase::Downloading,
                format!("Downloading {}", entry.path),
                h_status.clone(),
                r_status.clone(),
                bytes,
                total,
            );
        },
    )?;
    let kind = if entry.path == HUBERT_FILE {
        "hubert"
    } else {
        "rmvpe"
    };
    let output = shared_root.join(format!("{kind}.vfrm"));
    let existing_valid = if kind == "hubert" {
        validate_hubert(output.clone()).is_ok()
    } else {
        validate_rmvpe(output.clone()).is_ok()
    };
    if !existing_valid {
        static NEXT_SHARED_TEMP: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let temp = output.with_extension(format!(
            "tmp-{}-{}.vfrm",
            std::process::id(),
            NEXT_SHARED_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let publish_result = (|| -> LibraryResult<()> {
            // Prefer hard-linking to avoid duplicating ~740 MB on the same volume,
            // falling back to copy + write-handle sync across volumes.
            if fs::hard_link(&downloaded, &temp).is_err() {
                fs::copy(&downloaded, &temp)?;
                fs::OpenOptions::new().write(true).open(&temp)?.sync_all()?;
            }
            fs::rename(&temp, &output)?;
            Ok(())
        })();
        if publish_result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        publish_result?;
    }
    if kind == "hubert" {
        validate_hubert(output.clone())?;
    } else {
        validate_rmvpe(output.clone())?;
    }
    Ok(output)
}

fn shared_status(root: &Path) -> (AcousticDependencyStatus, AcousticDependencyStatus) {
    let dir = root.join("shared");
    (
        dependency_status("hubert", local_shared(&dir, "hubert"), Some(HUBERT_SIZE)),
        dependency_status("rmvpe", local_shared(&dir, "rmvpe"), Some(RMVPE_SIZE)),
    )
}

fn local_shared(root: &Path, kind: &str) -> Option<PathBuf> {
    let path = root.join(format!("{kind}.vfrm"));
    let valid = if kind == "hubert" {
        validate_hubert(path.clone()).is_ok()
    } else {
        validate_rmvpe(path.clone()).is_ok()
    };
    valid.then_some(path)
}

fn dependency_status(
    kind: &str,
    path: Option<PathBuf>,
    expected: Option<u64>,
) -> AcousticDependencyStatus {
    let size = path
        .as_ref()
        .and_then(|path| fs::metadata(path).ok())
        .map_or(0, |metadata| metadata.len());
    AcousticDependencyStatus {
        kind: kind.into(),
        present: path.is_some(),
        path,
        size_bytes: size,
        expected_size_bytes: expected,
        source: Some(SHARED_REPOSITORY.into()),
    }
}

fn validate_hubert(path: PathBuf) -> LibraryResult<PathBuf> {
    let inspection = vocal_model::inspect_model_artifact(&path)?;
    if !inspection.components.hubert.present {
        return Err(LibraryError::new(
            "acoustic",
            "Selected file is not a HuBERT VFRM",
        ));
    }
    Ok(path)
}

fn validate_rmvpe(path: PathBuf) -> LibraryResult<PathBuf> {
    let inspection = vocal_model::inspect_model_artifact(&path)?;
    if !inspection.components.rmvpe.present {
        return Err(LibraryError::new(
            "acoustic",
            "Selected file is not an RMVPE VFRM",
        ));
    }
    Ok(path)
}

fn bound_model_path(
    model: &Path,
    shared: &(AcousticDependencyStatus, AcousticDependencyStatus),
    root: &Path,
) -> Option<PathBuf> {
    let bound = root.join("bound");
    if !bound.is_dir() {
        return None;
    }
    let h = shared.0.path.as_ref()?;
    let r = shared.1.path.as_ref()?;
    let mut hash = Sha256::new();
    hash.update(file_hash_cached(model, &bound).ok()?);
    hash.update(file_hash_cached(h, &bound).ok()?);
    hash.update(file_hash_cached(r, &bound).ok()?);
    let digest = hash.finalize();
    Some(bound.join(format!("{:x}.vfrm", digest)))
}

fn valid_complete(path: &Path) -> bool {
    vocal_model::inspect_model_artifact(path)
        .is_ok_and(|inspection| inspection.components.automatic_tensor_rt)
}

// One bounded sidecar per canonical path. Misses (including read-only
// caches and old formats) are harmless. Never trust a partial record.
fn hash_key(path: &Path, stat: &fs::Metadata) -> Option<[u8; 32]> {
    let nanos = stat
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let mut key = Sha256::new();
    key.update(b"vocal-file-hash-v1");
    key.update(path.as_os_str().as_encoded_bytes());
    key.update(stat.len().to_le_bytes());
    key.update(nanos.to_le_bytes());
    Some(key.finalize().into())
}

fn read_digest(path: &Path, key: [u8; 32]) -> Option<[u8; 32]> {
    let mut bytes = [0u8; 96];
    let mut file = File::open(path).ok()?;
    if file.metadata().ok()?.len() != 96 {
        return None;
    }
    file.read_exact(&mut bytes).ok()?;
    if bytes[..32] != key || Sha256::digest(&bytes[..64])[..] != bytes[64..] {
        return None;
    }
    bytes[32..64].try_into().ok()
}

fn store_digest(path: &Path, key: [u8; 32], digest: [u8; 32]) {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temp = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let Ok(mut file) = File::create_new(&temp) else {
        return;
    };
    let mut bytes = [0; 96];
    bytes[..32].copy_from_slice(&key);
    bytes[32..64].copy_from_slice(&digest);
    let checksum = Sha256::digest(&bytes[..64]);
    bytes[64..].copy_from_slice(&checksum);
    let written = file.write_all(&bytes);
    drop(file);
    if written.is_err() || fs::rename(&temp, path).is_err() {
        let _ = fs::remove_file(temp);
    }
}

fn file_hash_cached(path: &Path, bound: &Path) -> LibraryResult<[u8; 32]> {
    let canonical = fs::canonicalize(path)?;
    let key = hash_key(&canonical, &fs::metadata(&canonical)?);
    let sidecar = bound.join(format!(
        ".{:x}.sha256",
        Sha256::digest(canonical.as_os_str().as_encoded_bytes())
    ));
    if let Some(key) = key
        && let Some(digest) = read_digest(&sidecar, key)
    {
        return Ok(digest);
    }
    let mut input = File::open(&canonical)?;
    let mut hash = Sha256::new();
    let mut bytes = [0; 128 * 1024];
    loop {
        let count = input.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        hash.update(&bytes[..count]);
    }
    let digest: [u8; 32] = hash.finalize().into();
    if let Some(key) = key {
        if Some(key) != hash_key(&canonical, &fs::metadata(&canonical)?) {
            return Err(LibraryError::new(
                "cache",
                "Dependency changed during hashing",
            ));
        }
        store_digest(&sidecar, key, digest);
    }
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_shared_cache_requires_both_verified_artifacts() {
        let root = std::env::temp_dir().join(format!("vocal-missing-deps-{}", std::process::id()));
        let shared = shared_status(&root);
        for (artifact, kind, expected) in [
            (&shared.0, "hubert", HUBERT_SIZE),
            (&shared.1, "rmvpe", RMVPE_SIZE),
        ] {
            assert_eq!(artifact.kind, kind);
            assert!(!artifact.present);
            assert!(artifact.path.is_none());
            assert_eq!(artifact.expected_size_bytes, Some(expected));
            assert_eq!(artifact.source.as_deref(), Some(SHARED_REPOSITORY));
        }
        assert!(bound_model_path(Path::new("missing.vfrm"), &shared, &root).is_none());
    }

    #[test]
    fn dependency_hash_survives_reopen_and_rejects_corruption_and_replacement() {
        let dir = std::env::temp_dir().join(format!("vocal-digest-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("voice");
        fs::write(&path, b"abc").unwrap();
        let first = file_hash_cached(&path, &dir).unwrap();
        let sidecar = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .find(|p| p.extension().is_some_and(|e| e == "sha256"))
            .unwrap();
        let key = hash_key(
            &fs::canonicalize(&path).unwrap(),
            &fs::metadata(&path).unwrap(),
        )
        .unwrap();
        assert_eq!(read_digest(&sidecar, key), Some(first));
        fs::write(&sidecar, [0; 96]).unwrap();
        assert_eq!(read_digest(&sidecar, key), None);
        assert_eq!(file_hash_cached(&path, &dir).unwrap(), first);
        fs::write(&path, b"changed").unwrap();
        assert_ne!(file_hash_cached(&path, &dir).unwrap(), first);
        assert_eq!(read_digest(&sidecar, key), None);
        fs::remove_file(path).unwrap();
        fs::remove_file(sidecar).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn cancellation_and_completion_are_monotonic() {
        for cancel_first in [false, true] {
            let jobs = DependencyManager::new(|_| {});
            {
                let mut state = jobs.state.lock().unwrap();
                state.status.job_id = 1;
                state.status.phase = DependencyPhase::Binding;
            }
            if cancel_first {
                let cancelling = jobs.cancel(1).unwrap();
                assert_eq!(cancelling.phase, DependencyPhase::Cancelling);
                jobs.update(1, |s| s.phase = DependencyPhase::Downloading);
                assert_eq!(jobs.cancel(1).unwrap().revision, cancelling.revision);
            }
            jobs.update(1, |s| s.phase = DependencyPhase::Cancelled);
            let done = jobs.status();
            jobs.update(1, |s| s.phase = DependencyPhase::Binding);
            assert_eq!(jobs.cancel(1).unwrap().phase, DependencyPhase::Cancelled);
            assert_eq!(jobs.status().revision, done.revision);
            assert!(!jobs.status().phase.is_active());
        }
    }

    #[test]
    fn registry_and_phase_contract_are_stable() {
        assert_eq!(SHARED_REPOSITORY, "MosRat/vfrm-models");
        assert!(!DependencyPhase::Ready.is_active());
        assert!(DependencyPhase::Downloading.is_active());
        let value = serde_json::to_value(DependencyPhase::NeedsConsent).unwrap();
        assert_eq!(value, "needsConsent");
    }
}
