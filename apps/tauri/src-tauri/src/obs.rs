//! Tauri commands for one-click OBS Studio plugin installation, status
//! inspection, and clean uninstall.

use std::path::PathBuf;

use vocal_obs_install::{
    InstallOutcome, InstallTarget, ObsInstallError, ObsPluginStatus, UninstallOutcome,
    discover_local_install_source, inspect_obs_plugin_status, install_obs_plugin,
    resolve_install_target, run_elevated_helper, uninstall_obs_plugin,
};
use vocal_runtime::DataPaths;

use crate::error::{GuiError, GuiResult};

fn parse_target(target_dir: Option<String>) -> InstallTarget {
    match target_dir.as_deref().map(str::trim) {
        None | Some("") | Some("auto") => InstallTarget::Auto,
        Some("programdata") | Some("standard") => InstallTarget::ProgramData,
        Some(dir) => InstallTarget::Directory(PathBuf::from(dir)),
    }
}

fn find_cli_helper_exe() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let exe_dir = exe.parent()?;
    for candidate in [
        exe_dir.join("vocal-fast.exe"),
        exe_dir.join("resources").join("vocal-fast.exe"),
    ] {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    for ancestor in exe_dir.ancestors() {
        for profile in ["release", "debug"] {
            let candidate = ancestor.join("target").join(profile).join("vocal-fast.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn map_obs_error(err: ObsInstallError) -> GuiError {
    tracing::warn!(target: "vocal.obs", %err, "OBS plugin operation failed");
    GuiError::Routing(err.to_string())
}

#[tauri::command]
pub async fn obs_plugin_status(target_dir: Option<String>) -> GuiResult<ObsPluginStatus> {
    tauri::async_runtime::spawn_blocking(move || {
        let data_root = Some(DataPaths::resolve().root().to_path_buf());
        let source = discover_local_install_source(None, data_root);
        let target = parse_target(target_dir);
        Ok(inspect_obs_plugin_status(source.as_ref(), &target))
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[tauri::command]
pub async fn obs_plugin_install(target_dir: Option<String>) -> GuiResult<InstallOutcome> {
    tauri::async_runtime::spawn_blocking(move || {
        let data_root = Some(DataPaths::resolve().root().to_path_buf());
        let source = discover_local_install_source(None, data_root).ok_or_else(|| {
            GuiError::Routing(
                "Bundled OBS plugin files (vocal-fast-obs.dll / vocal_fast_core.dll) were not found."
                    .into(),
            )
        })?;
        let target = parse_target(target_dir.clone());
        match install_obs_plugin(&source, &target) {
            Ok(outcome) => Ok(outcome),
            Err(ObsInstallError::PermissionDenied { path, message }) => {
                let Some(cli_exe) = find_cli_helper_exe() else {
                    return Err(GuiError::Routing(format!(
                        "Permission denied writing '{}': {message}",
                        path.display()
                    )));
                };
                let dest = resolve_install_target(&target);
                let target_arg = target_dir
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "auto".into());
                let args = vec![
                    "obs".into(),
                    "install".into(),
                    "--target".into(),
                    target_arg,
                    "--runtime-dir".into(),
                    source.runtime_dir.display().to_string(),
                    "--plugin-dll".into(),
                    source.plugin_dll.display().to_string(),
                    "--data-dir".into(),
                    source.data_dir.display().to_string(),
                    "--no-elevate".into(),
                ];
                run_elevated_helper(&cli_exe, &args).map_err(map_obs_error)?;
                Ok(InstallOutcome {
                    installed_dll: dest.plugin_dll_path,
                    installed_data_dir: dest.plugin_data_dir.clone(),
                    manifest_path: dest.plugin_data_dir.join("install-manifest.json"),
                    runtime_dir: source.runtime_dir,
                    portable: dest.portable,
                    obs_restart_required: vocal_obs_install::is_obs_running(),
                    elevated: true,
                    plugin_version: source.plugin_version,
                })
            }
            Err(err) => Err(map_obs_error(err)),
        }
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[tauri::command]
pub async fn obs_plugin_uninstall(target_dir: Option<String>) -> GuiResult<UninstallOutcome> {
    tauri::async_runtime::spawn_blocking(move || {
        let target = parse_target(target_dir.clone());
        match uninstall_obs_plugin(&target) {
            Ok(outcome) => Ok(outcome),
            Err(ObsInstallError::PermissionDenied { path, message }) => {
                let Some(cli_exe) = find_cli_helper_exe() else {
                    return Err(GuiError::Routing(format!(
                        "Permission denied removing '{}': {message}",
                        path.display()
                    )));
                };
                let dest = resolve_install_target(&target);
                let target_arg = target_dir
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "auto".into());
                let args = vec![
                    "obs".into(),
                    "uninstall".into(),
                    "--target".into(),
                    target_arg,
                    "--no-elevate".into(),
                ];
                run_elevated_helper(&cli_exe, &args).map_err(map_obs_error)?;
                Ok(UninstallOutcome {
                    removed_files: 0,
                    target_dll: dest.plugin_dll_path,
                    obs_restart_required: vocal_obs_install::is_obs_running(),
                })
            }
            Err(err) => Err(map_obs_error(err)),
        }
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[tauri::command]
pub async fn obs_pick_directory() -> GuiResult<Option<String>> {
    #[cfg(windows)]
    {
        tauri::async_runtime::spawn_blocking(|| {
            Ok(rfd::FileDialog::new()
                .set_title("Choose OBS Studio or Plugin Directory")
                .pick_folder()
                .map(|path| path.display().to_string()))
        })
        .await
        .map_err(|e| GuiError::Internal(e.to_string()))?
    }
    #[cfg(not(windows))]
    {
        Ok(None)
    }
}
