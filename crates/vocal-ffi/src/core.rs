//! Shared core context owned by `VfCore`.

use std::path::PathBuf;
use std::sync::Arc;

use vocal_runtime::{DataPaths, RuntimeConfig, RuntimeContext};

use crate::dll_audit::{RuntimeDllAudit, inspect_runtime_dlls};
use crate::logging::HostLogger;

pub(crate) struct CoreInner {
    pub data_paths: DataPaths,
    pub logger: HostLogger,
}

impl CoreInner {
    pub fn new(data_dir: Option<PathBuf>, logger: HostLogger) -> Arc<Self> {
        let data_paths = match data_dir {
            Some(root) => DataPaths::from_root(root),
            None => DataPaths::resolve(),
        };
        Arc::new(Self { data_paths, logger })
    }

    pub fn list_models_json(&self, directory_override: Option<&str>) -> Result<String, String> {
        let root = directory_override
            .map(str::trim)
            .filter(|dir| !dir.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.data_paths.model_library_dir().display().to_string());
        let runtime = RuntimeContext::new(RuntimeConfig::default()).map_err(|e| e.to_string())?;
        let catalog = runtime
            .scan_model_directory(root)
            .map_err(|e| e.to_string())?;
        serde_json::to_string(&catalog).map_err(|e| e.to_string())
    }

    pub fn list_backends_json(&self) -> Result<String, String> {
        let catalog = self
            .logger
            .with_scoped_tracing(vocal_runtime::detect_processing_backends);
        serde_json::to_string(&catalog).map_err(|e| e.to_string())
    }

    pub fn check_runtime_dlls(&self) -> RuntimeDllAudit {
        inspect_runtime_dlls(&self.logger)
    }
}
