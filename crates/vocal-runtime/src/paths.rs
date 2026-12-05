//! Shared on-disk data and cache layout for all vocal-fast frontends (desktop
//! app, OBS plugin, and CLI).
//!
//! Model libraries, compiled TensorRT pipelines, stage plan caches, JIT caches,
//! DirectML sources, and CPU sources live under a single data root so multiple
//! frontends reuse artifacts without duplicating hundreds of MiB on disk.
//! Frontend-specific settings stay isolated per frontend name so concurrent
//! frontends never clobber each other's configuration files.

use std::path::{Path, PathBuf};

/// Optional environment override for the shared data root.
pub const VOCAL_DATA_DIR_ENV: &str = "VOCAL_DATA_DIR";

/// Resolved directory layout rooted at a single shared data directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DataPaths {
    root: PathBuf,
}

impl Default for DataPaths {
    fn default() -> Self {
        Self::resolve()
    }
}

impl DataPaths {
    /// Construct a layout rooted at an explicit directory.
    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Resolve the shared data root from `VOCAL_DATA_DIR` or platform defaults.
    pub fn resolve() -> Self {
        if let Some(explicit) = std::env::var_os(VOCAL_DATA_DIR_ENV)
            && !explicit.is_empty()
        {
            return Self::from_root(explicit);
        }
        Self::from_root(default_data_root())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn model_library_dir(&self) -> PathBuf {
        self.root.join("model-library")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    pub fn tensorrt_pipelines_dir(&self) -> PathBuf {
        self.cache_dir().join("tensorrt").join("pipelines")
    }

    pub fn tensorrt_plans_dir(&self) -> PathBuf {
        self.cache_dir().join("tensorrt").join("plans")
    }

    pub fn tensorrt_runtime_dir(&self) -> PathBuf {
        self.cache_dir().join("tensorrt").join("runtime")
    }

    pub fn directml_cache_dir(&self) -> PathBuf {
        self.cache_dir().join("directml")
    }

    pub fn cpu_cache_dir(&self) -> PathBuf {
        self.cache_dir().join("offline")
    }

    /// Per-frontend configuration path under `<root>/config/<frontend>.json`.
    pub fn config_path_for_frontend(&self, frontend: &str) -> PathBuf {
        let name: String = frontend
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let stem = if name.is_empty() {
            "default".to_string()
        } else {
            name
        };
        self.root.join("config").join(format!("{stem}.json"))
    }
}

fn default_data_root() -> PathBuf {
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("vocal-fast")
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .filter(|v| !v.is_empty())
                    .map(|v| PathBuf::from(v).join(".local").join("share"))
            })
            .unwrap_or_else(std::env::temp_dir)
            .join("vocal-fast")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_paths_share_single_root() {
        let paths = DataPaths::from_root("C:/data/vocal-fast");
        assert_eq!(paths.root(), Path::new("C:/data/vocal-fast"));
        assert_eq!(
            paths.model_library_dir(),
            PathBuf::from("C:/data/vocal-fast").join("model-library")
        );
        assert_eq!(
            paths.tensorrt_pipelines_dir(),
            PathBuf::from("C:/data/vocal-fast")
                .join("cache")
                .join("tensorrt")
                .join("pipelines")
        );
        assert_eq!(
            paths.tensorrt_plans_dir(),
            PathBuf::from("C:/data/vocal-fast")
                .join("cache")
                .join("tensorrt")
                .join("plans")
        );
        assert_eq!(
            paths.tensorrt_runtime_dir(),
            PathBuf::from("C:/data/vocal-fast")
                .join("cache")
                .join("tensorrt")
                .join("runtime")
        );
        assert_eq!(
            paths.directml_cache_dir(),
            PathBuf::from("C:/data/vocal-fast")
                .join("cache")
                .join("directml")
        );
        assert_eq!(
            paths.cpu_cache_dir(),
            PathBuf::from("C:/data/vocal-fast")
                .join("cache")
                .join("offline")
        );
    }

    #[test]
    fn frontend_config_names_are_sanitized_and_isolated() {
        let paths = DataPaths::from_root("C:/data/vocal-fast");
        assert_eq!(
            paths.config_path_for_frontend("OBS"),
            PathBuf::from("C:/data/vocal-fast")
                .join("config")
                .join("obs.json")
        );
        assert_eq!(
            paths.config_path_for_frontend("../desktop/app"),
            PathBuf::from("C:/data/vocal-fast")
                .join("config")
                .join("___desktop_app.json")
        );
        assert_eq!(
            paths.config_path_for_frontend(""),
            PathBuf::from("C:/data/vocal-fast")
                .join("config")
                .join("default.json")
        );
    }
}
