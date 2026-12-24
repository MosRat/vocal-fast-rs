//! Zero-network local acoustic discovery and binding shared by Tauri, CLI,
//! and OBS/FFI without requiring HTTP or archive dependencies.

use crate::error::{RuntimeError, RuntimeResult};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};
use vocal_model::{AcousticKind, RvcVersion};

/// Where a resolved HuBERT or RMVPE component comes from for bound cache identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum AcousticOrigin {
    Standalone(PathBuf),
    EmbeddedInBundle(PathBuf),
}

#[cfg(feature = "model-import")]
impl AcousticOrigin {
    pub(crate) fn path(&self) -> &Path {
        match self {
            Self::Standalone(path) | Self::EmbeddedInBundle(path) => path,
        }
    }

    pub(crate) fn source_label(&self, voice: &Path) -> String {
        match self {
            Self::Standalone(_) => "local".into(),
            Self::EmbeddedInBundle(path) if path == voice => "embedded".into(),
            Self::EmbeddedInBundle(_) => "bundle".into(),
        }
    }
}

/// Update a bound-bundle SHA-256 key identically across Desktop (`dependencies.rs`)
/// and OBS/FFI (`offline_bundle.rs`) so both reuse the exact same cached `.vfrm`.
pub(crate) fn hash_acoustic_origin<E>(
    hash: &mut Sha256,
    kind: AcousticKind,
    origin: &AcousticOrigin,
    mut hash_file: impl FnMut(&Path) -> Result<[u8; 32], E>,
) -> Result<(), E> {
    match origin {
        AcousticOrigin::Standalone(path) => {
            hash.update(hash_file(path)?);
        }
        AcousticOrigin::EmbeddedInBundle(path) => {
            hash.update(b"embedded-acoustic-v1");
            hash.update(kind.as_str().as_bytes());
            hash.update(hash_file(path)?);
        }
    }
    Ok(())
}

/// Candidate `shared/` directories searched in deterministic priority order:
/// up to 3 ancestor levels from the voice file (covering flat libraries,
/// `<collection>/voices/<voice>.vfrm` -> `<collection>/shared`, and nested
/// `<root>/<collection>/voices/<voice>.vfrm` -> `<root>/shared`), followed by
/// the configured model library and the writable cache root.
pub(crate) fn candidate_shared_dirs(
    model: Option<&Path>,
    library_directory: Option<&Path>,
    cache_root: &Path,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(model_path) = model {
        let mut cursor = model_path.parent();
        for _ in 0..3 {
            let Some(dir) = cursor else { break };
            candidates.push(dir.join("shared"));
            cursor = dir.parent();
        }
    }
    if let Some(lib) = library_directory {
        candidates.push(lib.join("shared"));
    }
    candidates.push(cache_root.join("shared"));
    let mut unique = Vec::new();
    let mut seen = HashSet::new();
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        let canonical = fs::canonicalize(&dir).unwrap_or(dir);
        if seen.insert(canonical.clone()) {
            unique.push(canonical);
        }
    }
    unique
}

pub(crate) fn validate_standalone_acoustic_file(
    path: &Path,
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
) -> Result<(), String> {
    let (config, summary) =
        vocal_model::validate_acoustic_file(path, Some(kind)).map_err(|_| match kind {
            AcousticKind::Hubert => "Selected file is not a HuBERT VFRM".to_owned(),
            AcousticKind::Rmvpe => "Selected file is not an RMVPE VFRM".to_owned(),
        })?;
    if kind == AcousticKind::Hubert
        && let Some(version) = hubert_version
    {
        config
            .validate_rvc_version(version)
            .map_err(|e| e.to_string())?;
        summary
            .validate_hubert_projection(version)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(crate) fn find_in_shared_dirs(
    dirs: &[PathBuf],
    kind: AcousticKind,
    hubert_version: Option<RvcVersion>,
) -> Option<PathBuf> {
    let names: &[&str] = match kind {
        AcousticKind::Hubert if hubert_version == Some(RvcVersion::V1) => {
            &["hubert-v1.vfrm", "hubert.vfrm", "hubert.vfr"]
        }
        AcousticKind::Hubert => &["hubert.vfrm", "hubert.vfr", "hubert-v1.vfrm"],
        AcousticKind::Rmvpe => &["rmvpe.vfrm", "rmvpe.vfr"],
    };
    for dir in dirs {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file()
                && validate_standalone_acoustic_file(&candidate, kind, hubert_version).is_ok()
            {
                return Some(fs::canonicalize(&candidate).unwrap_or(candidate));
            }
        }
        let mut others: Vec<_> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| !s.starts_with('.') && !names.contains(&s))
                    && p.extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("vfrm"))
            })
            .collect();
        others.sort();
        for path in others {
            if path.is_file()
                && validate_standalone_acoustic_file(&path, kind, hubert_version).is_ok()
            {
                return Some(fs::canonicalize(&path).unwrap_or(path));
            }
        }
    }
    None
}

/// Discover standalone canonical HuBERT and RMVPE files across local `shared/`
/// folders without touching the network, optionally filtering HuBERT for a
/// specific RVC version (e.g., requiring `final_proj` tensors for RVC v1).
pub fn resolve_local_shared_acoustics_for_version(
    model_path: Option<&Path>,
    library_directory: Option<&Path>,
    cache_directory: Option<&Path>,
    hubert_version: Option<RvcVersion>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let cache_root = cache_directory
        .map(Path::to_path_buf)
        .unwrap_or_else(|| crate::DataPaths::resolve().model_library_dir());
    let dirs = candidate_shared_dirs(model_path, library_directory, &cache_root);
    let hubert = find_in_shared_dirs(&dirs, AcousticKind::Hubert, hubert_version);
    let rmvpe = find_in_shared_dirs(&dirs, AcousticKind::Rmvpe, None);
    (hubert, rmvpe)
}

/// Discover standalone canonical HuBERT and RMVPE files across local `shared/`
/// folders without touching the network.
pub fn resolve_local_shared_acoustics(
    model_path: Option<&Path>,
    library_directory: Option<&Path>,
    cache_directory: Option<&Path>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    resolve_local_shared_acoustics_for_version(model_path, library_directory, cache_directory, None)
}

/// Offline-only resolution and local binding for hosts such as OBS/FFI.
/// Never touches the network; reuses a complete bundle, a cached bound bundle,
/// or binds from verified local `shared/` weights into `<cache_root>/bound/`.
pub fn prepare_offline_bundle(
    model_path: &Path,
    library_directory: Option<&Path>,
    cache_directory: Option<&Path>,
) -> RuntimeResult<PathBuf> {
    let model = vocal_model::resolve_model_path(model_path)?;
    let inspection = vocal_model::inspect_model_artifact(&model)?;
    if !inspection.components.synth.present {
        return Err(RuntimeError::Config(
            "select a voice model; this file contains only acoustic weights".into(),
        ));
    }
    if inspection.components.automatic_tensor_rt {
        return Ok(model);
    }
    let is_vfrm = model
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("vfr") || ext.eq_ignore_ascii_case("vfrm"));
    if !is_vfrm || vocal_model::read_rvc_synth_header(&model).is_err() {
        return Err(RuntimeError::Config(
            "Convert this manifest or raw checkpoint to a canonical VFRM in the desktop app before using it here".into(),
        ));
    }
    let version = inspection.manifest.rvc_version()?;
    let cache_root = cache_directory
        .map(Path::to_path_buf)
        .unwrap_or_else(|| crate::DataPaths::resolve().model_library_dir());
    let dirs = candidate_shared_dirs(Some(&model), library_directory, &cache_root);
    let hubert_origin = if inspection.components.hubert.present {
        Some(AcousticOrigin::EmbeddedInBundle(model.clone()))
    } else {
        find_in_shared_dirs(&dirs, AcousticKind::Hubert, Some(version))
            .map(AcousticOrigin::Standalone)
    };
    let rmvpe_origin = if inspection.components.rmvpe.present {
        Some(AcousticOrigin::EmbeddedInBundle(model.clone()))
    } else {
        find_in_shared_dirs(&dirs, AcousticKind::Rmvpe, None).map(AcousticOrigin::Standalone)
    };
    let (Some(h_origin), Some(r_origin)) = (hubert_origin, rmvpe_origin) else {
        return Err(RuntimeError::Config(
            "This voice model needs shared HuBERT and RMVPE weights. Prepare or load it once in the vocal-fast desktop app first.".into(),
        ));
    };
    let bound_dir = cache_root.join("bound");
    fs::create_dir_all(&bound_dir).map_err(|error| crate::error::io_at(&bound_dir, error))?;
    let mut hash = Sha256::new();
    hash.update(file_sha256(&model)?);
    hash_acoustic_origin(&mut hash, AcousticKind::Hubert, &h_origin, file_sha256)?;
    hash_acoustic_origin(&mut hash, AcousticKind::Rmvpe, &r_origin, file_sha256)?;
    let output = bound_dir.join(format!("{:x}.vfrm", hash.finalize()));
    let valid = || {
        vocal_model::inspect_model_artifact(&output)
            .is_ok_and(|info| info.components.automatic_tensor_rt)
    };
    if !valid() {
        let acoustic_cache = cache_root.join(".acoustic-cache");
        let h_file = match &h_origin {
            AcousticOrigin::Standalone(path) => path.clone(),
            AcousticOrigin::EmbeddedInBundle(path) => vocal_model::materialize_acoustic_component(
                path,
                AcousticKind::Hubert,
                &acoustic_cache,
            )?,
        };
        let r_file = match &r_origin {
            AcousticOrigin::Standalone(path) => path.clone(),
            AcousticOrigin::EmbeddedInBundle(path) => vocal_model::materialize_acoustic_component(
                path,
                AcousticKind::Rmvpe,
                &acoustic_cache,
            )?,
        };
        static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let temp = bound_dir.join(format!(
            ".bound-offline-{}-{}.vfrm",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let write_result = (|| -> RuntimeResult<()> {
            vocal_model::bundle_rvc_cache(&model, &h_file, &r_file, &temp)?;
            if let Err(error) = fs::rename(&temp, &output) {
                if !valid() {
                    return Err(crate::error::io_at(&output, error));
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
    Ok(output)
}

fn file_sha256(path: &Path) -> RuntimeResult<[u8; 32]> {
    let mut file = File::open(path).map_err(|error| crate::error::io_at(path, error))?;
    let mut hash = Sha256::new();
    let mut buf = [0u8; 128 * 1024];
    loop {
        let count = file
            .read(&mut buf)
            .map_err(|error| crate::error::io_at(path, error))?;
        if count == 0 {
            break;
        }
        hash.update(&buf[..count]);
    }
    Ok(hash.finalize().into())
}
