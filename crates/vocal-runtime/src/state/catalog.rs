use super::{ModelCatalog, ModelCatalogEntry, ModelCatalogIssue, ModelSummary};
use crate::error::{RuntimeError, RuntimeResult};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};
use vocal_model::{
    ModelArtifactKind, ModelLoadConfig, RvcModelManifest, inspect_model_artifact_with_config,
    model_artifact_kind,
};

pub(super) fn scan_model_directory_impl(root_input: String) -> RuntimeResult<ModelCatalog> {
    // Catalog inspection only reads filesystem metadata and never mutates
    // runtime state. Do not take the control operation mutex here: a slow
    // antivirus/network directory scan must not stall audio processing.
    let root = PathBuf::from(root_input);
    let root = fs::canonicalize(&root).map_err(|error| RuntimeError::Io {
        path: root.clone(),
        message: error.to_string(),
    })?;
    if !root.is_dir() {
        return Err(RuntimeError::Config(format!(
            "model library is not a directory: {}",
            root.display()
        )));
    }

    const MAX_DEPTH: usize = 3;
    const MAX_ENTRIES: usize = 512;
    const MAX_MODEL_FILES: usize = 4096;
    const MAX_ISSUES: usize = 512;
    const MAX_SCAN_METADATA_BYTES: u64 = 4 * 1024 * 1024;
    let load_config = ModelLoadConfig {
        max_metadata_bytes: MAX_SCAN_METADATA_BYTES,
        ..ModelLoadConfig::default()
    };
    let default_library_root =
        fs::canonicalize(crate::DataPaths::resolve().model_library_dir()).ok();
    let is_default_library = default_library_root.as_deref() == Some(root.as_path());
    let mut directories = vec![(root.clone(), 0_usize)];
    let mut visited = HashSet::new();
    let mut entries = Vec::new();
    let mut issues = Vec::new();
    let mut model_files_seen = 0_usize;
    while let Some((directory, depth)) = directories.pop() {
        if model_files_seen >= MAX_MODEL_FILES {
            break;
        }
        if !visited.insert(directory.clone()) {
            continue;
        }
        let read_dir = match fs::read_dir(&directory) {
            Ok(read_dir) => read_dir,
            Err(error) => {
                push_catalog_issue(
                    &mut issues,
                    MAX_ISSUES,
                    directory.display().to_string(),
                    error.to_string(),
                );
                continue;
            }
        };
        for item in read_dir {
            if entries.len() >= MAX_ENTRIES {
                push_catalog_issue(
                    &mut issues,
                    MAX_ISSUES,
                    root.display().to_string(),
                    format!("model library limit reached ({MAX_ENTRIES} entries)"),
                );
                break;
            }
            let item = match item {
                Ok(item) => item,
                Err(error) => {
                    push_catalog_issue(
                        &mut issues,
                        MAX_ISSUES,
                        directory.display().to_string(),
                        error.to_string(),
                    );
                    continue;
                }
            };
            let path = item.path();
            // Import/cache/editor staging is never a published library artifact.
            let file_name = item.file_name();
            let file_name_lossy = file_name.to_string_lossy();
            if file_name_lossy.starts_with('.') {
                continue;
            }
            if is_default_library
                && depth == 0
                && matches!(file_name_lossy.as_ref(), "bound" | "catalog-cache")
            {
                continue;
            }
            let metadata = match item.metadata() {
                Ok(metadata) => metadata,
                Err(error) => {
                    push_catalog_issue(
                        &mut issues,
                        MAX_ISSUES,
                        path.display().to_string(),
                        error.to_string(),
                    );
                    continue;
                }
            };
            if metadata.is_dir() {
                let canonical_path = match canonical_library_path(&path, &root) {
                    Ok(path) => path,
                    Err(error) => {
                        push_catalog_issue(
                            &mut issues,
                            MAX_ISSUES,
                            path.display().to_string(),
                            error,
                        );
                        continue;
                    }
                };
                if depth < MAX_DEPTH {
                    directories.push((canonical_path, depth + 1));
                }
                continue;
            }
            if !metadata.is_file() || !is_model_catalog_file(&path) {
                continue;
            }
            model_files_seen = model_files_seen.saturating_add(1);
            if model_files_seen > MAX_MODEL_FILES {
                push_catalog_issue(
                    &mut issues,
                    MAX_ISSUES,
                    root.display().to_string(),
                    format!("model file scan limit reached ({MAX_MODEL_FILES} files)"),
                );
                break;
            }
            let canonical_path = match canonical_library_path(&path, &root) {
                Ok(path) => path,
                Err(error) => {
                    push_catalog_issue(&mut issues, MAX_ISSUES, path.display().to_string(), error);
                    continue;
                }
            };
            let inspection = match inspect_model_artifact_with_config(&path, &load_config) {
                Ok(inspection) => inspection,
                Err(error) => {
                    let is_named_manifest = path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| {
                            name.eq_ignore_ascii_case("manifest.json")
                                || name.eq_ignore_ascii_case("model.json")
                                || name.eq_ignore_ascii_case("vocal-fast.json")
                        });
                    if is_named_manifest || is_vfrm_path(&path) {
                        push_catalog_issue(
                            &mut issues,
                            MAX_ISSUES,
                            path.display().to_string(),
                            error.to_string(),
                        );
                    }
                    continue;
                }
            };
            let manifest = inspection.manifest;
            let path_string = canonical_path.display().to_string();
            let artifact_bytes = metadata.len();
            let kind = model_artifact_kind(&canonical_path).unwrap_or(ModelArtifactKind::Manifest);
            let referenced_bytes = if kind == ModelArtifactKind::Manifest {
                referenced_model_bytes(&canonical_path, &manifest)
            } else {
                0
            };
            entries.push(ModelCatalogEntry {
                path: path_string,
                kind,
                size_bytes: artifact_bytes.saturating_add(referenced_bytes),
                modified_at_ms: metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                    .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
                    .unwrap_or_default(),
                components: inspection.components,
                model: ModelSummary::from(&manifest),
            });
        }
    }
    entries.sort_by(|left, right| {
        left.model
            .display_name
            .bytes()
            .map(|b| b.to_ascii_lowercase())
            .cmp(
                right
                    .model
                    .display_name
                    .bytes()
                    .map(|b| b.to_ascii_lowercase()),
            )
            .then_with(|| {
                right
                    .components
                    .automatic_tensor_rt
                    .cmp(&left.components.automatic_tensor_rt)
            })
            .then_with(|| {
                right
                    .components
                    .retrieval
                    .present
                    .cmp(&left.components.retrieval.present)
            })
            .then_with(|| artifact_priority(left.kind).cmp(&artifact_priority(right.kind)))
            .then_with(|| left.path.cmp(&right.path))
    });
    let mut vfrm_identities = HashSet::new();
    for entry in &entries {
        if entry.kind == ModelArtifactKind::Vfrm {
            vfrm_identities.insert(catalog_identity(entry));
        }
    }
    let mut seen_paths = HashSet::new();
    entries.retain(|entry| {
        if entry.kind == ModelArtifactKind::Manifest
            && vfrm_identities.contains(&catalog_identity(entry))
        {
            return false;
        }
        seen_paths.insert(entry.path.clone())
    });
    Ok(ModelCatalog {
        root: root.display().to_string(),
        entries,
        issues,
    })
}

fn is_vfrm_path(path: &Path) -> bool {
    path.extension()
        .and_then(|value| value.to_str())
        .is_some_and(|value| {
            value.eq_ignore_ascii_case("vfr") || value.eq_ignore_ascii_case("vfrm")
        })
}

fn is_model_catalog_file(path: &Path) -> bool {
    is_vfrm_path(path)
        || path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| value.eq_ignore_ascii_case("json"))
}

fn canonical_library_path(path: &Path, root: &Path) -> Result<PathBuf, String> {
    let canonical = fs::canonicalize(path).map_err(|error| error.to_string())?;
    if canonical.starts_with(root) {
        Ok(canonical)
    } else {
        Err("skipped path outside model library".into())
    }
}

fn artifact_priority(kind: ModelArtifactKind) -> u8 {
    match kind {
        ModelArtifactKind::Vfrm => 0,
        ModelArtifactKind::Manifest => 1,
    }
}

fn catalog_identity(entry: &ModelCatalogEntry) -> String {
    // Imports are independent records even when IDs match. Prefer a cache over
    // its manifest within the same folder.
    let model = &entry.model;
    if model.id.trim().is_empty() {
        return format!("path:{}", entry.path);
    }
    format!(
        "{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}",
        model.id,
        model.version,
        model.architecture,
        model.sample_rate,
        entry.components.automatic_tensor_rt,
        entry.components.retrieval.present,
        entry.components.synth.present,
        entry.components.hubert.present,
        entry.components.rmvpe.present,
        Path::new(&entry.path)
            .parent()
            .unwrap_or(Path::new(""))
            .display()
    )
}

fn push_catalog_issue(
    issues: &mut Vec<ModelCatalogIssue>,
    limit: usize,
    path: String,
    message: String,
) {
    if issues.len() < limit {
        issues.push(ModelCatalogIssue { path, message });
    }
}

fn referenced_model_bytes(manifest_path: &Path, manifest: &RvcModelManifest) -> u64 {
    let root = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let size = |relative: &str| {
        let candidate = root.join(relative);
        let canonical = fs::canonicalize(candidate).ok()?;
        if !canonical.starts_with(root) {
            return None;
        }
        fs::metadata(canonical).ok().map(|metadata| metadata.len())
    };
    size(&manifest.model_file)
        .unwrap_or_default()
        .saturating_add(
            manifest
                .index_file
                .as_deref()
                .and_then(size)
                .unwrap_or_default(),
        )
}
