//! One-click OBS Studio plugin discovery, installation, upgrade, and uninstall.
//!
//! Shared between `vocal-cli` (`vocal-fast obs ...`) and the Tauri desktop UI.

mod detect;
mod manifest;
mod ops;

pub use detect::{
    ObsInstallKind, ObsInstallation, PLUGIN_DLL_NAME, PLUGIN_ID, detect_obs_installations,
    is_obs_running, is_portable_obs_dir, looks_like_obs_root, program_data_dir,
};
pub use manifest::{
    CORE_DLL_NAME, INSTALL_MANIFEST_NAME, INSTALL_MANIFEST_SCHEMA_VERSION, InstallManifest,
    InstalledFileRecord, ObsPluginStatus, RUNTIME_POINTER_NAME, RuntimePointer,
};
pub use ops::{
    InstallOutcome, InstallSource, InstallTarget, ObsInstallError, UninstallOutcome,
    discover_local_install_source, inspect_obs_plugin_status, install_obs_plugin,
    resolve_install_target, run_elevated_helper, uninstall_obs_plugin,
};
