//! Shared in-process cache for VFRM packages.
//!
//! Package parsing is relatively expensive because it validates the compact
//! directory and owns a copy of every tensor. The cache keeps a weak reference
//! keyed by the file identity, so repeated model selection in a Tauri worker or
//! pipeline rebuild can reuse the parsed package without keeping unused voice
//! models alive forever.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, Weak},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{ModelError, ModelLoadConfig, ModelPackage, load_cache_selected};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Selection {
    All,
    Voice,
    Synth,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct ModelCacheKey {
    canonical_path: PathBuf,
    file_size: u64,
    modified: SystemTime,
    max_metadata_bytes: u64,
    max_tensors: u64,
    max_tensor_bytes: u64,
    validate_canonical: bool,
    selection: Selection,
}

/// Keep independently streamed weights and retrieval data on the same file revision.
pub struct SynthSource(ModelCacheKey);

impl SynthSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        Ok(Self(ModelCacheKey::from_path(
            path,
            &ModelLoadConfig::default(),
            Selection::Synth,
        )?))
    }

    pub fn weights(&self) -> Result<Arc<ModelPackage>, ModelError> {
        self.0.check_source()?;
        let package =
            shared_model_cache().load_synth(&self.0.canonical_path, &ModelLoadConfig::default())?;
        self.0.check_source()?;
        Ok(package)
    }

    pub fn index(&self) -> Result<Option<crate::RetrievalIndex>, ModelError> {
        self.0.check_source()?;
        let index = crate::RetrievalIndex::from_vfrm_path(&self.0.canonical_path)?;
        self.0.check_source()?;
        Ok(index)
    }
}

impl ModelCacheKey {
    fn check_source(&self) -> Result<(), ModelError> {
        let meta = fs::metadata(&self.canonical_path)?;
        if meta.len() != self.file_size || meta.modified().unwrap_or(UNIX_EPOCH) != self.modified {
            return Err(ModelError::InvalidCache("model changed during load".into()));
        }
        Ok(())
    }

    fn from_path(
        path: impl AsRef<Path>,
        config: &ModelLoadConfig,
        selection: Selection,
    ) -> Result<Self, ModelError> {
        let canonical_path = fs::canonicalize(path)?;
        let metadata = fs::metadata(&canonical_path)?;
        Ok(Self {
            canonical_path,
            file_size: metadata.len(),
            modified: metadata.modified().unwrap_or(UNIX_EPOCH),
            max_metadata_bytes: config.max_metadata_bytes,
            max_tensors: config.max_tensors,
            max_tensor_bytes: config.max_tensor_bytes,
            validate_canonical: config.validate_canonical,
            selection,
        })
    }
}

/// Weakly-held parsed model packages indexed by canonical path and file
/// signature. A caller owns the returned `Arc`; once all callers release it,
/// the next lookup will parse the file again if needed.
#[derive(Debug, Default)]
pub struct ModelPackageCache {
    entries: Mutex<HashMap<ModelCacheKey, Arc<Mutex<Weak<ModelPackage>>>>>,
}

fn live(entry: &Arc<Mutex<Weak<ModelPackage>>>) -> bool {
    Arc::strong_count(entry) > 1
        || entry
            .try_lock()
            .map_or(true, |package| package.strong_count() > 0)
}

impl ModelPackageCache {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub fn load(
        &self,
        path: impl AsRef<Path>,
        config: &ModelLoadConfig,
    ) -> Result<Arc<ModelPackage>, ModelError> {
        self.load_selected(path.as_ref(), config, Selection::All)
    }

    pub fn load_voice(
        &self,
        path: impl AsRef<Path>,
        config: &ModelLoadConfig,
    ) -> Result<Arc<ModelPackage>, ModelError> {
        self.load_selected(path.as_ref(), config, Selection::Voice)
    }

    /// Load parameters without embedded acoustic models or raw retrieval bytes.
    pub fn load_synth(
        &self,
        path: impl AsRef<Path>,
        config: &ModelLoadConfig,
    ) -> Result<Arc<ModelPackage>, ModelError> {
        self.load_selected(path.as_ref(), config, Selection::Synth)
    }

    fn load_selected(
        &self,
        path: &Path,
        config: &ModelLoadConfig,
        selection: Selection,
    ) -> Result<Arc<ModelPackage>, ModelError> {
        config.validate()?;
        let key = ModelCacheKey::from_path(path, config, selection)?;
        let entry = {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            entries.retain(|_, entry| live(entry));
            Arc::clone(entries.entry(key.clone()).or_default())
        };

        // Only identical requests wait together. Unrelated paths keep loading
        // concurrently, without duplicate multi-hundred-MiB package allocations.
        let mut current = entry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(package) = current.upgrade() {
            return Ok(package);
        }
        let package = Arc::new(load_cache_selected(&key.canonical_path, config, selection)?);
        key.check_source()?;
        *current = Arc::downgrade(&package);
        Ok(package)
    }

    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    pub fn len(&self) -> usize {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        entries.retain(|_, entry| live(entry));
        entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

static SHARED_MODEL_CACHE: OnceLock<ModelPackageCache> = OnceLock::new();

pub fn shared_model_cache() -> &'static ModelPackageCache {
    SHARED_MODEL_CACHE.get_or_init(ModelPackageCache::new)
}
