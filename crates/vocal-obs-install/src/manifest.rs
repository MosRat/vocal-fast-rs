//! Manifest, runtime pointer, and status models for OBS plugin installations.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::detect::ObsInstallation;

pub const INSTALL_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const INSTALL_MANIFEST_NAME: &str = "install-manifest.json";
pub const RUNTIME_POINTER_NAME: &str = "runtime-pointer.json";
pub const CORE_DLL_NAME: &str = "vocal_fast_core.dll";

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstalledFileRecord {
    pub path: PathBuf,
    pub sha256: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallManifest {
    pub schema_version: u32,
    pub plugin_version: String,
    pub core_abi_major: u32,
    pub installed_at_unix_ms: u64,
    pub runtime_dir: PathBuf,
    #[serde(default)]
    pub data_dir: Option<PathBuf>,
    pub portable: bool,
    pub files: Vec<InstalledFileRecord>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimePointer {
    pub runtime_dir: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_dir: Option<PathBuf>,
    pub plugin_version: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ObsPluginStatus {
    pub installed: bool,
    pub needs_upgrade: bool,
    pub obs_running: bool,
    pub available_version: String,
    pub installed_version: Option<String>,
    pub active_target: ObsInstallation,
    pub runtime_dir: Option<PathBuf>,
    pub runtime_core_present: bool,
    pub plugin_bundle_present: bool,
    pub installations: Vec<ObsInstallation>,
    pub issues: Vec<String>,
}
