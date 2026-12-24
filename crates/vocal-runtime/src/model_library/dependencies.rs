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
use vocal_model::{AcousticKind, ModelArtifactInspection, RvcVersion};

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
    #[serde(default)]
    pub metadata_only: bool,
}

use crate::offline_bundle::AcousticOrigin;

struct ResolvedPlan {
    voice_version: RvcVersion,
    hubert: Option<AcousticOrigin>,
    rmvpe: Option<AcousticOrigin>,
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

    /// Passive inspection returns status to the caller without broadcasting a
    /// global `jobId = 0` event that could race with another window or model.
    pub fn inspect(
        &self,
        request: &ModelDependencyRequest,
    ) -> LibraryResult<ModelDependencyStatus> {
        inspect_dependencies(request)
    }

    pub fn start(&self, request: ModelDependencyRequest) -> LibraryResult<ModelDependencyStatus> {
        if self.status().phase.is_active() {
            return Err(LibraryError::new(
                "busy",
                "A model dependency operation is already running",
            ));
        }
        let mut inspect_req = request.clone();
        inspect_req.metadata_only = false;
        let initial = inspect_dependencies(&inspect_req)?;
        if initial.phase == DependencyPhase::Ready {
            return Ok(initial);
        }
        if initial.phase == DependencyPhase::NeedsConsent && !request.allow_download {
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
            if state.status.phase == DependencyPhase::Cancelling
                || state.cancel.load(std::sync::atomic::Ordering::Acquire)
            {
                // Progress may have passed its cancellation check before cancel won.
                let mut next = state.status.clone();
                change(&mut next);
                if next.phase.is_active() {
                    return;
                }
                state.status.phase = DependencyPhase::Cancelled;
                state.status.message = "Dependency preparation cancelled".into();
                state.status.resolved_model_path = None;
                state.status.complete = false;
            } else {
                change(&mut state.status);
            }
            state.changed()
        };
        self.publish(status);
    }
}

/// Discover standalone canonical HuBERT and RMVPE files across local `shared/`
/// folders (near the voice, inside the configured model library, and in the
/// writable cache root).
pub fn resolve_local_shared_acoustics(
    model_path: Option<&Path>,
    library_directory: Option<&Path>,
    cache_directory: Option<&Path>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    crate::offline_bundle::resolve_local_shared_acoustics(
        model_path,
        library_directory,
        cache_directory,
    )
}

/// Offline-only resolution and local binding for hosts such as OBS/FFI.
/// Never touches the network; reuses a complete bundle, a cached bound bundle,
/// or binds from verified local `shared/` weights when present.
pub fn prepare_offline_bundle(
    model_path: &Path,
    library_directory: Option<&Path>,
    cache_directory: Option<&Path>,
) -> LibraryResult<PathBuf> {
    let request = ModelDependencyRequest {
        model_path: model_path.to_path_buf(),
        library_directory: library_directory.map(Path::to_path_buf),
        cache_directory: cache_directory.map(Path::to_path_buf),
        allow_download: false,
        hubert_source: None,
        rmvpe_source: None,
        metadata_only: false,
    };
    let cancel = AtomicBool::new(false);
    let (resolved, _, _) = execute(&request, &cancel, &mut |_, _, _, _, _, _| Ok(()))?;
    Ok(resolved)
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
    let cache_root = request
        .cache_directory
        .clone()
        .unwrap_or_else(default_library_directory);
    if inspection.components.automatic_tensor_rt
        && request.hubert_source.is_none()
        && request.rmvpe_source.is_none()
    {
        return Ok(ModelDependencyStatus {
            phase: DependencyPhase::Ready,
            message: "Model dependencies are ready".into(),
            model_path: Some(model.clone()),
            resolved_model_path: Some(model.clone()),
            hubert: embedded_status(&model, &inspection.components.hubert, AcousticKind::Hubert),
            rmvpe: embedded_status(&model, &inspection.components.rmvpe, AcousticKind::Rmvpe),
            complete: true,
            ..Default::default()
        });
    }
    ensure_canonical_synth(&model)?;
    let plan = resolve_local_plan(&model, &inspection, request, &cache_root)?;
    let hubert_status = origin_status(AcousticKind::Hubert, plan.hubert.as_ref(), &model);
    let rmvpe_status = origin_status(AcousticKind::Rmvpe, plan.rmvpe.as_ref(), &model);
    let bound = match (&plan.hubert, &plan.rmvpe) {
        (Some(h), Some(r)) => {
            bound_model_path_for_origins(&model, h, r, &cache_root, request.metadata_only)
                .filter(|path| valid_complete(path))
        }
        _ => None,
    };
    let phase = if bound.is_some() {
        DependencyPhase::Ready
    } else if plan.hubert.is_some() && plan.rmvpe.is_some() {
        DependencyPhase::Binding
    } else {
        DependencyPhase::NeedsConsent
    };
    let ready = bound.is_some();
    Ok(ModelDependencyStatus {
        phase,
        message: if ready {
            "Model dependencies are ready".into()
        } else if plan.hubert.is_some() && plan.rmvpe.is_some() {
            "Shared acoustic models are available; bind them to this voice".into()
        } else {
            "HuBERT and RMVPE are required for this voice model".into()
        },
        model_path: Some(model),
        resolved_model_path: bound,
        hubert: hubert_status,
        rmvpe: rmvpe_status,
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
    if inspection.components.automatic_tensor_rt
        && request.hubert_source.is_none()
        && request.rmvpe_source.is_none()
    {
        return Ok((
            model.clone(),
            embedded_status(&model, &inspection.components.hubert, AcousticKind::Hubert),
            embedded_status(&model, &inspection.components.rmvpe, AcousticKind::Rmvpe),
        ));
    }
    ensure_canonical_synth(&model)?;
    check_cancel(cancel)?;
    let mut plan = resolve_local_plan(&model, &inspection, request, &root)?;
    let shared_root = root.join("shared");
    if plan.hubert.is_none() || plan.rmvpe.is_none() {
        if !request.allow_download {
            return Err(LibraryError::new(
                "consentRequired",
                "Shared HuBERT and RMVPE weights are missing locally; download was not authorized",
            ));
        }
        fs::create_dir_all(&shared_root)?;
        progress(
            DependencyPhase::Listing,
            "Resolving the public shared model registry".into(),
            origin_status(AcousticKind::Hubert, plan.hubert.as_ref(), &model),
            origin_status(AcousticKind::Rmvpe, plan.rmvpe.as_ref(), &model),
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
        if plan.hubert.is_none() {
            let entry = find(HUBERT_FILE)?;
            let path = download_shared(
                &entry,
                &catalog.repository,
                &shared_root,
                AcousticKind::Hubert,
                Some(plan.voice_version),
                cancel,
                progress,
                origin_status(AcousticKind::Hubert, plan.hubert.as_ref(), &model),
                origin_status(AcousticKind::Rmvpe, plan.rmvpe.as_ref(), &model),
            )?;
            plan.hubert = Some(AcousticOrigin::Standalone(path));
        }
        if plan.rmvpe.is_none() {
            let entry = find(RMVPE_FILE)?;
            let path = download_shared(
                &entry,
                &catalog.repository,
                &shared_root,
                AcousticKind::Rmvpe,
                None,
                cancel,
                progress,
                origin_status(AcousticKind::Hubert, plan.hubert.as_ref(), &model),
                origin_status(AcousticKind::Rmvpe, plan.rmvpe.as_ref(), &model),
            )?;
            plan.rmvpe = Some(AcousticOrigin::Standalone(path));
        }
    }
    let h_origin = plan
        .hubert
        .ok_or_else(|| LibraryError::new("acoustic", "HuBERT source is unavailable"))?;
    let r_origin = plan
        .rmvpe
        .ok_or_else(|| LibraryError::new("acoustic", "RMVPE source is unavailable"))?;
    let hs = origin_status(AcousticKind::Hubert, Some(&h_origin), &model);
    let rs = origin_status(AcousticKind::Rmvpe, Some(&r_origin), &model);
    progress(
        DependencyPhase::Binding,
        "Binding shared acoustic models to the voice".into(),
        hs.clone(),
        rs.clone(),
        0,
        None,
    )?;
    check_cancel(cancel)?;
    let bound_dir = root.join("bound");
    fs::create_dir_all(&bound_dir)?;
    let output = bound_model_path_for_origins(&model, &h_origin, &r_origin, &root, false)
        .ok_or_else(|| LibraryError::new("cache", "Could not create a stable bound model path"))?;
    if !valid_complete(&output) {
        let acoustic_cache = root.join(".acoustic-cache");
        let h_file = materialize_origin(
            &h_origin,
            AcousticKind::Hubert,
            Some(plan.voice_version),
            &acoustic_cache,
        )?;
        let r_file = materialize_origin(&r_origin, AcousticKind::Rmvpe, None, &acoustic_cache)?;
        check_cancel(cancel)?;
        static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let temp = bound_dir.join(format!(
            ".bound-tmp-{}-{}.vfrm",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let write_result = (|| -> LibraryResult<()> {
            vocal_model::bundle_rvc_cache(&model, &h_file, &r_file, &temp)?;
            check_cancel(cancel)?;
            if let Err(error) = fs::rename(&temp, &output) {
                if !valid_complete(&output) {
                    return Err(error.into());
                }
                let _ = fs::remove_file(&temp);
            }
            Ok(())
        })();
        if write_result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        write_result?;
    }
    Ok((output, hs, rs))
}

fn ensure_canonical_synth(model: &Path) -> LibraryResult<()> {
    let is_vfrm = model
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("vfr") || ext.eq_ignore_ascii_case("vfrm"));
    if !is_vfrm || vocal_model::read_rvc_synth_header(model).is_err() {
        return Err(LibraryError::new(
            "needsConversion",
            "Convert this manifest or raw checkpoint to a canonical VFRM in Models before binding shared acoustic weights",
        ));
    }
    Ok(())
}

fn resolve_local_plan(
    model: &Path,
    inspection: &ModelArtifactInspection,
    request: &ModelDependencyRequest,
    cache_root: &Path,
) -> LibraryResult<ResolvedPlan> {
    let voice_version = inspection.manifest.rvc_version()?;
    let shared_dirs = candidate_shared_dirs(
        Some(model),
        request.library_directory.as_deref(),
        cache_root,
    );
    let hubert = resolve_single_component(
        AcousticKind::Hubert,
        request.hubert_source.as_deref(),
        model,
        inspection.components.hubert.present,
        Some(voice_version),
        &shared_dirs,
    )?;
    let rmvpe = resolve_single_component(
        AcousticKind::Rmvpe,
        request.rmvpe_source.as_deref(),
        model,
        inspection.components.rmvpe.present,
        None,
        &shared_dirs,
    )?;
    Ok(ResolvedPlan {
        voice_version,
        hubert,
        rmvpe,
    })
}

pub(super) fn resolve_single_component(
    kind: AcousticKind,
    explicit: Option<&Path>,
    model: &Path,
    embedded_in_voice: bool,
    hubert_version: Option<RvcVersion>,
    shared_dirs: &[PathBuf],
) -> LibraryResult<Option<AcousticOrigin>> {
    if let Some(path) = explicit {
        return Ok(Some(validate_explicit_source(path, kind, hubert_version)?));
    }
    if embedded_in_voice {
        return Ok(Some(AcousticOrigin::EmbeddedInBundle(model.to_path_buf())));
    }
    if let Some(found) = find_in_shared_dirs(shared_dirs, kind, hubert_version) {
        return Ok(Some(AcousticOrigin::Standalone(found)));
    }
    Ok(None)
}

fn validate_explicit_source(
    path: &Path,
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
) -> LibraryResult<AcousticOrigin> {
    let resolved = vocal_model::resolve_model_path(path)?;
    if validate_standalone_acoustic(&resolved, kind, hubert_version).is_ok() {
        return Ok(AcousticOrigin::Standalone(resolved));
    }
    let inspection = vocal_model::inspect_model_artifact(&resolved)?;
    let has_component = match kind {
        AcousticKind::Hubert => inspection.components.hubert.present,
        AcousticKind::Rmvpe => inspection.components.rmvpe.present,
    };
    if has_component && inspection.components.synth.present {
        if kind == AcousticKind::Hubert
            && let Some(version) = hubert_version
        {
            vocal_model::validate_embedded_hubert(&resolved, version)?;
        }
        return Ok(AcousticOrigin::EmbeddedInBundle(resolved));
    }
    // Re-run standalone validation to return a specific version/kind error.
    validate_standalone_acoustic(&resolved, kind, hubert_version)?;
    Ok(AcousticOrigin::Standalone(resolved))
}

fn candidate_shared_dirs(
    model: Option<&Path>,
    library_directory: Option<&Path>,
    cache_root: &Path,
) -> Vec<PathBuf> {
    crate::offline_bundle::candidate_shared_dirs(model, library_directory, cache_root)
}

fn find_in_shared_dirs(
    dirs: &[PathBuf],
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
) -> Option<PathBuf> {
    crate::offline_bundle::find_in_shared_dirs(dirs, kind, hubert_version)
}

pub(super) fn materialize_origin(
    origin: &AcousticOrigin,
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
    cache_root: &Path,
) -> LibraryResult<PathBuf> {
    match origin {
        AcousticOrigin::Standalone(path) => {
            validate_standalone_acoustic(path, kind, hubert_version)?;
            Ok(path.clone())
        }
        AcousticOrigin::EmbeddedInBundle(bundle) => {
            let extracted = vocal_model::materialize_acoustic_component(bundle, kind, cache_root)?;
            validate_standalone_acoustic(&extracted, kind, hubert_version)?;
            Ok(extracted)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn download_shared(
    entry: &RemoteFile,
    repository: &RemoteRepository,
    shared_root: &Path,
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
    cancel: &AtomicBool,
    progress: Progress<'_>,
    h_status: AcousticDependencyStatus,
    r_status: AcousticDependencyStatus,
) -> LibraryResult<PathBuf> {
    let cache = shared_root.join(".downloads");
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
    publish_shared(&downloaded, shared_root, kind, hubert_version, cancel)
}

fn publish_shared(
    downloaded: &Path,
    shared_root: &Path,
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
    cancel: &AtomicBool,
) -> LibraryResult<PathBuf> {
    let kind_name = kind.as_str();
    // Serialize destination selection with publication across concurrent processes.
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(shared_root.join(format!(".{kind_name}.lock")))?;
    fs2::FileExt::lock_exclusive(&lock)?;
    check_cancel(cancel)?;
    let mut output = shared_root.join(format!("{kind_name}.vfrm"));
    if kind == AcousticKind::Hubert
        && hubert_version.is_some()
        && validate_standalone_acoustic(&output, kind, None).is_ok()
        && validate_standalone_acoustic(&output, kind, hubert_version).is_err()
    {
        output = shared_root.join(if hubert_version == Some(RvcVersion::V1) {
            "hubert-v1.vfrm"
        } else {
            "hubert-v2.vfrm"
        });
    }
    let existing_valid = validate_standalone_acoustic(&output, kind, hubert_version).is_ok();
    if !existing_valid {
        static NEXT_SHARED_TEMP: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let temp = shared_root.join(format!(
            ".{kind_name}.tmp-{}-{}.vfrm",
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
            // Validate acoustic schema, kind, and RVC version BEFORE publishing
            // over `shared/{kind}.vfrm` so a bad artifact never poisons the cache.
            if let Err(error) = validate_standalone_acoustic(&temp, kind, hubert_version) {
                let _ = fs::remove_file(&downloaded);
                return Err(error);
            }
            check_cancel(cancel)?;
            if let Err(error) = fs::rename(&temp, &output) {
                if validate_standalone_acoustic(&output, kind, hubert_version).is_err() {
                    return Err(error.into());
                }
                let _ = fs::remove_file(&temp);
            }
            Ok(())
        })();
        if publish_result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        publish_result?;
    }
    validate_standalone_acoustic(&output, kind, hubert_version)?;
    Ok(output)
}

#[cfg(test)]
fn shared_status(root: &Path) -> (AcousticDependencyStatus, AcousticDependencyStatus) {
    let dir = root.join("shared");
    let dirs = if dir.is_dir() { vec![dir] } else { Vec::new() };
    (
        dependency_status(
            "hubert",
            find_in_shared_dirs(&dirs, AcousticKind::Hubert, None),
            Some(HUBERT_SIZE),
            None,
        ),
        dependency_status(
            "rmvpe",
            find_in_shared_dirs(&dirs, AcousticKind::Rmvpe, None),
            Some(RMVPE_SIZE),
            None,
        ),
    )
}

fn origin_status(
    kind: AcousticKind,
    origin: Option<&AcousticOrigin>,
    voice: &Path,
) -> AcousticDependencyStatus {
    let expected = Some(match kind {
        AcousticKind::Hubert => HUBERT_SIZE,
        AcousticKind::Rmvpe => RMVPE_SIZE,
    });
    match origin {
        Some(origin) => dependency_status(
            kind.as_str(),
            Some(origin.path().to_path_buf()),
            expected,
            Some(origin.source_label(voice)),
        ),
        None => dependency_status(kind.as_str(), None, expected, None),
    }
}

fn embedded_status(
    model: &Path,
    component: &vocal_model::ModelComponent,
    kind: AcousticKind,
) -> AcousticDependencyStatus {
    let expected = Some(match kind {
        AcousticKind::Hubert => HUBERT_SIZE,
        AcousticKind::Rmvpe => RMVPE_SIZE,
    });
    AcousticDependencyStatus {
        kind: kind.as_str().into(),
        present: component.present,
        path: Some(model.to_path_buf()),
        size_bytes: component.size_bytes,
        expected_size_bytes: expected,
        source: Some("embedded".into()),
    }
}

fn dependency_status(
    kind: &str,
    path: Option<PathBuf>,
    expected: Option<u64>,
    source_override: Option<String>,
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
        source: source_override.or_else(|| Some(SHARED_REPOSITORY.into())),
    }
}

fn validate_standalone_acoustic(
    path: &Path,
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
) -> LibraryResult<()> {
    crate::offline_bundle::validate_standalone_acoustic_file(path, kind, hubert_version)
        .map_err(|message| LibraryError::new("acoustic", message))
}

fn bound_model_path_for_origins(
    model: &Path,
    hubert: &AcousticOrigin,
    rmvpe: &AcousticOrigin,
    root: &Path,
    metadata_only: bool,
) -> Option<PathBuf> {
    let bound = root.join("bound");
    if !bound.is_dir() {
        return None;
    }
    let mut hash = Sha256::new();
    hash.update(file_hash_cached(model, &bound, metadata_only).ok()?);
    hash_origin(
        &mut hash,
        AcousticKind::Hubert,
        hubert,
        &bound,
        metadata_only,
    )?;
    hash_origin(&mut hash, AcousticKind::Rmvpe, rmvpe, &bound, metadata_only)?;
    let digest = hash.finalize();
    Some(bound.join(format!("{:x}.vfrm", digest)))
}

fn hash_origin(
    hash: &mut Sha256,
    kind: AcousticKind,
    origin: &AcousticOrigin,
    bound: &Path,
    metadata_only: bool,
) -> Option<()> {
    crate::offline_bundle::hash_acoustic_origin(hash, kind, origin, |path| {
        file_hash_cached(path, bound, metadata_only)
    })
    .ok()
}

#[cfg(test)]
fn bound_model_path(
    model: &Path,
    shared: &(AcousticDependencyStatus, AcousticDependencyStatus),
    root: &Path,
) -> Option<PathBuf> {
    let h = AcousticOrigin::Standalone(shared.0.path.clone()?);
    let r = AcousticOrigin::Standalone(shared.1.path.clone()?);
    bound_model_path_for_origins(model, &h, &r, root, false)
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

fn file_hash_cached(path: &Path, bound: &Path, metadata_only: bool) -> LibraryResult<[u8; 32]> {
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
    if metadata_only {
        return Err(LibraryError::new(
            "cache",
            "Cached digest unavailable in metadata-only mode",
        ));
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
    use vocal_model::{
        ACOUSTIC_TENSOR_SCHEMA, ModelPackage, RVC_TENSOR_SCHEMA, RvcModelManifest, RvcSynthConfig,
        Tensor, TensorDType, write_cache,
    };

    fn tiny_synth_package(id: &str) -> ModelPackage {
        let synth = RvcSynthConfig {
            feature_width: 768,
            uses_f0: true,
            sample_rate: 32_000,
            hidden_channels: 2,
            latent_channels: 2,
            filter_channels: 2,
            attention_heads: 1,
            encoder_layers: 1,
            encoder_kernel: 1,
            relative_window: 1,
            relative_heads: 1,
            norm_epsilon: 1e-5,
            speakers: 1,
            speaker_channels: 1,
            decoder_channels: 2,
            resblock_type: 2,
            resblock_kernels: vec![1],
            resblock_dilations: vec![vec![1, 1]],
            upsample_rates: vec![2],
            upsample_kernels: vec![2],
            flow_blocks: 1,
            flow_layers: 1,
            flow_kernel: 1,
            flow_dilations: vec![1],
        };
        let shapes = synth.tensor_shapes().unwrap();
        let tensors = shapes
            .into_iter()
            .map(|(name, shape)| {
                let count = shape.iter().product::<u64>() as usize;
                Tensor {
                    name,
                    dtype: TensorDType::F32,
                    shape,
                    data: vec![0u8; count * 4],
                }
            })
            .collect();
        ModelPackage {
            manifest: RvcModelManifest {
                id: id.into(),
                display_name: id.into(),
                architecture: "rvc-v2".into(),
                version: "v2".into(),
                sample_rate: 32_000,
                model_file: "model.pth".into(),
                index_file: None,
                source: "test".into(),
                notes: None,
            },
            metadata: serde_json::json!({
                "canonical_schema": RVC_TENSOR_SCHEMA,
                "rvc_config": synth,
            }),
            tensors,
        }
    }

    fn tiny_acoustic_package(kind: AcousticKind, seed: u8) -> ModelPackage {
        let kind_str = kind.as_str();
        let name = format!("{kind_str}.weight");
        ModelPackage {
            manifest: RvcModelManifest {
                id: format!("shared-{kind_str}"),
                display_name: kind_str.into(),
                architecture: format!("rvc-{kind_str}"),
                version: "v2".into(),
                sample_rate: 16_000,
                model_file: format!("{kind_str}.vfrm"),
                index_file: None,
                source: "test".into(),
                notes: None,
            },
            metadata: serde_json::json!({
                "canonical_schema": ACOUSTIC_TENSOR_SCHEMA,
                "kind": kind_str,
                "graph_schema": "test",
                "node_count": 1,
                "inputs": [{"name": "waveform", "shape": [1, 160], "dtype": 1}],
                "outputs": [{"name": "out", "shape": [1, 2], "dtype": 1}],
                "tensor_map": [{"canonical": name, "source": "weight"}],
            }),
            tensors: vec![Tensor {
                name,
                dtype: TensorDType::F32,
                shape: vec![2],
                data: vec![seed; 8],
            }],
        }
    }

    fn temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn v1_publication_preserves_v2_and_import_skips_incompatible_bundle() {
        let root = temp_dir("hubert-version");
        let shared = root.join("shared");
        fs::create_dir_all(&shared).unwrap();
        let old = shared.join("hubert.vfrm");
        let kind = AcousticKind::Hubert;
        let mut pkg = tiny_acoustic_package(kind, 1);
        write_cache(&old, &pkg).unwrap();
        let before = fs::read(&old).unwrap();
        for (name, shape) in [("weight", vec![768u64, 256]), ("bias", vec![256])] {
            pkg.tensors.push(Tensor {
                name: format!("hubert.model.final_proj.{name}"),
                dtype: TensorDType::F32,
                data: vec![0; 4 * shape.iter().product::<u64>() as usize],
                shape,
            });
        }
        let bad = root.join("integer-projection.vfrm");
        let bias = pkg.tensors.last_mut().unwrap();
        bias.dtype = TensorDType::U8;
        bias.data.truncate(256);
        write_cache(&bad, &pkg).unwrap();
        assert!(validate_standalone_acoustic(&bad, kind, Some(RvcVersion::V1)).is_err());
        let bias = pkg.tensors.last_mut().unwrap();
        bias.dtype = TensorDType::F32;
        bias.data.resize(1024, 0);
        let download = root.join("new.vfrm");
        write_cache(&download, &pkg).unwrap();
        let cancel = AtomicBool::new(false);
        let new = publish_shared(&download, &shared, kind, Some(RvcVersion::V1), &cancel).unwrap();
        assert_eq!(new, shared.join("hubert-v1.vfrm"));
        assert_eq!(before, fs::read(&old).unwrap());
        for (v, p) in [(RvcVersion::V1, &new), (RvcVersion::V2, &old)] {
            assert_eq!(
                find_in_shared_dirs(std::slice::from_ref(&shared), kind, Some(v)).unwrap(),
                fs::canonicalize(p).unwrap()
            );
        }
        let synth = root.join("voice.vfrm");
        let r = shared.join("rmvpe.vfrm");
        write_cache(&synth, &tiny_synth_package("v2")).unwrap();
        write_cache(&r, &tiny_acoustic_package(AcousticKind::Rmvpe, 2)).unwrap();
        let a = root.join("a.vfrm");
        let b = root.join("b.vfrm");
        vocal_model::bundle_rvc_cache(&synth, &old, &r, &a).unwrap();
        assert!(validate_explicit_source(&a, kind, Some(RvcVersion::V1)).is_err());
        assert!(
            super::super::convert::find_bundle(&root, Some(RvcVersion::V1), &cancel)
                .unwrap()
                .is_none()
        );
        // When HuBERT is already satisfied and only RMVPE is missing (None),
        // the V2 complete bundle can still supply RMVPE.
        assert_eq!(
            super::super::convert::find_bundle(&root, None, &cancel).unwrap(),
            Some(a)
        );
        vocal_model::bundle_rvc_cache(&synth, &new, &r, &b).unwrap();
        assert_eq!(
            super::super::convert::find_bundle(&root, Some(RvcVersion::V1), &cancel).unwrap(),
            Some(b)
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn partial_import_keeps_embedded_hubert_and_fills_missing_rmvpe() {
        use super::super::{ImportSource, ModelImportRequest, convert};
        let root = temp_dir("partial-import");
        let shared = root.join("shared");
        fs::create_dir_all(&shared).unwrap();
        let h = root.join("embedded.vfrm");
        let r = shared.join("rmvpe.vfrm");
        write_cache(&h, &tiny_acoustic_package(AcousticKind::Hubert, 3)).unwrap();
        write_cache(
            shared.join("hubert.vfrm"),
            &tiny_acoustic_package(AcousticKind::Hubert, 4),
        )
        .unwrap();
        write_cache(&r, &tiny_acoustic_package(AcousticKind::Rmvpe, 5)).unwrap();
        let synth = root.join("voice.vfrm");
        let mut pkg = tiny_synth_package("partial");
        let data = fs::read(&h).unwrap();
        pkg.tensors.push(Tensor {
            name: vocal_model::HUBERT_BUNDLE_TENSOR.into(),
            dtype: TensorDType::U8,
            shape: vec![data.len() as u64],
            data,
        });
        write_cache(&synth, &pkg).unwrap();
        let request = ModelImportRequest {
            source: ImportSource::Local {
                model_path: synth.clone(),
                index_path: None,
            },
            display_name: "test".into(),
            library_directory: Some(root.clone()),
            acoustic_bundle: None,
            hubert_source: None,
            rmvpe_source: None,
        };
        let info = vocal_model::inspect_model_artifact(&synth).unwrap();
        let (actual_h, actual_r) =
            convert::acoustic_sources(&request, &root, &synth, &info, &AtomicBool::new(false))
                .unwrap()
                .unwrap();
        let output = root.join("imported.vfrm");
        vocal_model::bundle_rvc_cache(&synth, actual_h, actual_r, &output).unwrap();
        let [bundled_h, bundled_r] =
            vocal_model::materialize_acoustic_sources(&output, root.join("verify")).unwrap();
        assert_eq!(fs::read(bundled_h).unwrap(), fs::read(h).unwrap());
        assert_eq!(fs::read(bundled_r).unwrap(), fs::read(r).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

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
    fn custom_library_shared_acoustics_resolve_and_bind_offline() {
        let root = temp_dir("vocal-custom-lib-deps");
        let library = root.join("archive");
        let cache = root.join("cache");
        let voices = library.join("distribution-large").join("voices");
        let shared = library.join("shared");
        fs::create_dir_all(&voices).unwrap();
        fs::create_dir_all(&shared).unwrap();

        let voice = voices.join("starrail.vfrm");
        write_cache(&voice, &tiny_synth_package("starrail")).unwrap();
        write_cache(
            shared.join("hubert.vfrm"),
            &tiny_acoustic_package(AcousticKind::Hubert, 1),
        )
        .unwrap();
        write_cache(
            shared.join("rmvpe.vfrm"),
            &tiny_acoustic_package(AcousticKind::Rmvpe, 2),
        )
        .unwrap();

        let request = ModelDependencyRequest {
            model_path: voice.clone(),
            library_directory: Some(library.clone()),
            cache_directory: Some(cache.clone()),
            allow_download: false,
            hubert_source: None,
            rmvpe_source: None,
            metadata_only: false,
        };
        let inspected = inspect_dependencies(&request).unwrap();
        assert_eq!(inspected.phase, DependencyPhase::Binding);
        assert!(inspected.hubert.present);
        assert!(inspected.rmvpe.present);

        let bound = prepare_offline_bundle(&voice, Some(&library), Some(&cache)).unwrap();
        assert!(valid_complete(&bound));
        assert!(bound.starts_with(cache.join("bound")));

        let after = inspect_dependencies(&request).unwrap();
        assert_eq!(after.phase, DependencyPhase::Ready);
        assert_eq!(after.resolved_model_path.as_deref(), Some(bound.as_path()));

        // Replacing HuBERT with a distinct explicit file must produce a distinct
        // bound cache entry instead of reusing the prior binding.
        let alt_hubert = root.join("alt-hubert.vfrm");
        write_cache(&alt_hubert, &tiny_acoustic_package(AcousticKind::Hubert, 9)).unwrap();
        let override_req = ModelDependencyRequest {
            hubert_source: Some(alt_hubert),
            ..request.clone()
        };
        let override_inspected = inspect_dependencies(&override_req).unwrap();
        assert_eq!(override_inspected.phase, DependencyPhase::Binding);
        assert_ne!(
            override_inspected.resolved_model_path.as_deref(),
            Some(bound.as_path())
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn explicit_complete_bundle_source_and_allow_download_false_guard() {
        let root = temp_dir("vocal-explicit-bundle-deps");
        let cache = root.join("cache");
        let voice = root.join("voice.vfrm");
        let h_path = root.join("h.vfrm");
        let r_path = root.join("r.vfrm");
        let complete_bundle = root.join("complete.vfrm");

        write_cache(&voice, &tiny_synth_package("voice")).unwrap();
        write_cache(&h_path, &tiny_acoustic_package(AcousticKind::Hubert, 3)).unwrap();
        write_cache(&r_path, &tiny_acoustic_package(AcousticKind::Rmvpe, 4)).unwrap();
        vocal_model::bundle_rvc_cache(&voice, &h_path, &r_path, &complete_bundle).unwrap();

        // Missing acoustics with allow_download = false must fail in execute
        // without making any network requests.
        let missing_req = ModelDependencyRequest {
            model_path: voice.clone(),
            library_directory: None,
            cache_directory: Some(cache.clone()),
            allow_download: false,
            hubert_source: None,
            rmvpe_source: None,
            metadata_only: false,
        };
        let err = execute(
            &missing_req,
            &AtomicBool::new(false),
            &mut |_, _, _, _, _, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "consentRequired");

        // Providing a complete voice bundle as an explicit HuBERT/RMVPE source
        // extracts the embedded components and binds cleanly offline.
        let bundle_src_req = ModelDependencyRequest {
            hubert_source: Some(complete_bundle.clone()),
            rmvpe_source: Some(complete_bundle.clone()),
            ..missing_req
        };
        let inspected = inspect_dependencies(&bundle_src_req).unwrap();
        assert_eq!(inspected.phase, DependencyPhase::Binding);
        let (bound, _, _) = execute(
            &bundle_src_req,
            &AtomicBool::new(false),
            &mut |_, _, _, _, _, _| Ok(()),
        )
        .unwrap();
        assert!(valid_complete(&bound));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn non_canonical_manifest_is_rejected_before_dependency_consent() {
        let root = temp_dir("vocal-manifest-deps");
        let manifest = root.join("manifest.json");
        fs::write(root.join("model.pth"), [0u8; 8]).unwrap();
        fs::write(
            &manifest,
            serde_json::to_vec(&serde_json::json!({
                "id": "raw",
                "display_name": "Raw",
                "architecture": "rvc-v2",
                "version": "v2",
                "sample_rate": 40000,
                "model_file": "model.pth",
                "index_file": null,
                "source": "test",
                "notes": null
            }))
            .unwrap(),
        )
        .unwrap();
        let req = ModelDependencyRequest {
            model_path: manifest,
            library_directory: Some(root.clone()),
            cache_directory: Some(root.join("cache")),
            allow_download: false,
            hubert_source: None,
            rmvpe_source: None,
            metadata_only: false,
        };
        let err = inspect_dependencies(&req).unwrap_err();
        assert_eq!(err.code, "needsConversion");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dependency_hash_survives_reopen_and_rejects_corruption_and_replacement() {
        let dir = std::env::temp_dir().join(format!("vocal-digest-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("voice");
        fs::write(&path, b"abc").unwrap();
        let first = file_hash_cached(&path, &dir, false).unwrap();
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
        assert_eq!(file_hash_cached(&path, &dir, true).unwrap(), first);
        fs::write(&sidecar, [0; 96]).unwrap();
        assert_eq!(read_digest(&sidecar, key), None);
        assert!(file_hash_cached(&path, &dir, true).is_err());
        assert_eq!(file_hash_cached(&path, &dir, false).unwrap(), first);
        fs::write(&path, b"changed").unwrap();
        assert_ne!(file_hash_cached(&path, &dir, false).unwrap(), first);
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
            jobs.update(1, |s| {
                s.phase = if cancel_first {
                    s.complete = true;
                    s.resolved_model_path = Some("late.vfrm".into());
                    DependencyPhase::Ready
                } else {
                    DependencyPhase::Cancelled
                }
            });
            let done = jobs.status();
            assert!(done.resolved_model_path.is_none());
            assert!(!done.complete);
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
