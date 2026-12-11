//! Atomic OBS plugin install, upgrade, status inspection, uninstall, and
//! optional single-UAC elevation fallback.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::detect::{ObsInstallation, PLUGIN_DLL_NAME, detect_obs_installations, is_obs_running};
use crate::manifest::{
    CORE_DLL_NAME, INSTALL_MANIFEST_NAME, INSTALL_MANIFEST_SCHEMA_VERSION, InstallManifest,
    InstalledFileRecord, ObsPluginStatus, RUNTIME_POINTER_NAME, RuntimePointer,
};

const CORE_ABI_MAJOR: u32 = 1;

#[derive(Debug, Error)]
pub enum ObsInstallError {
    #[error("required plugin source file is missing: {0}")]
    SourceMissing(PathBuf),
    #[error("OBS Studio is currently locking '{path}'. Close OBS Studio and try again.")]
    ObsRunningLocked { path: PathBuf },
    #[error("permission denied while modifying '{path}': {message}")]
    PermissionDenied { path: PathBuf, message: String },
    #[error("invalid install target: {0}")]
    InvalidTarget(String),
    #[error("elevated installer helper failed: {0}")]
    ElevationFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("manifest serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Clone, Debug)]
pub struct InstallSource {
    pub plugin_dll: PathBuf,
    pub data_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub data_root: Option<PathBuf>,
    pub plugin_version: String,
}

#[derive(Clone, Debug, Default)]
pub enum InstallTarget {
    /// Automatically pick the first detected OBS installation (preferring
    /// detected portable/Scoop or standard OBS, falling back to ProgramData).
    #[default]
    Auto,
    /// Standard `%ProgramData%\obs-studio\plugins\vocal-fast-obs`.
    ProgramData,
    /// Explicit OBS directory (portable or standard) or custom plugin root.
    Directory(PathBuf),
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallOutcome {
    pub installed_dll: PathBuf,
    pub installed_data_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub runtime_dir: PathBuf,
    pub portable: bool,
    pub obs_restart_required: bool,
    pub elevated: bool,
    pub plugin_version: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UninstallOutcome {
    pub removed_files: usize,
    pub target_dll: PathBuf,
    pub obs_restart_required: bool,
}

/// Resolve an [`InstallTarget`] into a concrete [`ObsInstallation`].
pub fn resolve_install_target(target: &InstallTarget) -> ObsInstallation {
    match target {
        InstallTarget::Auto => detect_obs_installations()
            .into_iter()
            .next()
            .unwrap_or_else(|| {
                ObsInstallation::standard_program_data(
                    None,
                    "Standard OBS Studio (%ProgramData%\\obs-studio\\plugins)",
                )
            }),
        InstallTarget::ProgramData => ObsInstallation::standard_program_data(
            None,
            "Standard OBS Studio (%ProgramData%\\obs-studio\\plugins)",
        ),
        InstallTarget::Directory(dir) => ObsInstallation::custom_directory(dir.clone()),
    }
}

/// Discover bundled OBS plugin assets relative to the current executable or
/// workspace layout (for both packaged installers and local dev builds).
pub fn discover_local_install_source(
    explicit_runtime_dir: Option<PathBuf>,
    data_root: Option<PathBuf>,
) -> Option<InstallSource> {
    let exe = std::env::current_exe().ok()?;
    let exe_dir = exe.parent()?;
    let version = env!("CARGO_PKG_VERSION").to_owned();

    // 1. Packaged app layout:
    //    <app_dir>/vocal_fast_core.dll
    //    <app_dir>/obs-plugin/bin/64bit/vocal-fast-obs.dll
    //    <app_dir>/obs-plugin/data/...
    let packaged_runtime = explicit_runtime_dir
        .clone()
        .unwrap_or_else(|| exe_dir.to_path_buf());
    for obs_bundle_dir in [
        exe_dir.join("obs-plugin"),
        exe_dir.join("resources").join("obs-plugin"),
    ] {
        let dll = obs_bundle_dir
            .join("bin")
            .join("64bit")
            .join(PLUGIN_DLL_NAME);
        let data = obs_bundle_dir.join("data");
        if dll.is_file() && data.is_dir() && packaged_runtime.join(CORE_DLL_NAME).is_file() {
            return Some(InstallSource {
                plugin_dll: dll,
                data_dir: data,
                runtime_dir: packaged_runtime,
                data_root,
                plugin_version: version,
            });
        }
    }

    // 2. Development workspace layout: walk up from exe to find Cargo.toml + crates/vocal-obs/data.
    for ancestor in exe_dir.ancestors() {
        let data_dir = ancestor.join("crates").join("vocal-obs").join("data");
        if !data_dir.is_dir() {
            continue;
        }
        for profile in ["release-plugin", "release", "debug"] {
            let target_dir = ancestor.join("target").join(profile);
            let plugin_dll = target_dir.join("vocal_fast_obs.dll");
            let core_dll = target_dir.join(CORE_DLL_NAME);
            if plugin_dll.is_file() && core_dll.is_file() {
                return Some(InstallSource {
                    plugin_dll,
                    data_dir,
                    runtime_dir: explicit_runtime_dir.unwrap_or(target_dir),
                    data_root,
                    plugin_version: version,
                });
            }
        }
    }
    None
}

pub fn inspect_obs_plugin_status(
    source: Option<&InstallSource>,
    target: &InstallTarget,
) -> ObsPluginStatus {
    let installations = detect_obs_installations();
    let active_target = match target {
        InstallTarget::Auto => installations
            .first()
            .cloned()
            .unwrap_or_else(|| resolve_install_target(target)),
        _ => resolve_install_target(target),
    };
    let obs_running = is_obs_running();
    let available_version = source
        .map(|s| s.plugin_version.clone())
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned());

    let dll_exists = active_target.plugin_dll_path.is_file();
    let manifest_path = manifest_path_for(&active_target);
    let manifest = fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<InstallManifest>(&raw).ok());

    let pointer_path = runtime_pointer_path_for(&active_target);
    let pointer = fs::read_to_string(&pointer_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<RuntimePointer>(&raw).ok());

    let runtime_dir = pointer
        .as_ref()
        .map(|p| p.runtime_dir.clone())
        .or_else(|| manifest.as_ref().map(|m| m.runtime_dir.clone()))
        .or_else(|| source.map(|s| s.runtime_dir.clone()));

    let runtime_core_present = runtime_dir
        .as_ref()
        .is_some_and(|dir| dir.join(CORE_DLL_NAME).is_file());
    let plugin_bundle_present = source.is_some_and(|s| {
        s.plugin_dll.is_file() && s.data_dir.is_dir() && s.runtime_dir.join(CORE_DLL_NAME).is_file()
    });

    let installed_version = manifest
        .as_ref()
        .map(|m| m.plugin_version.clone())
        .or_else(|| pointer.as_ref().map(|p| p.plugin_version.clone()));

    let mut issues = Vec::new();
    let mut needs_upgrade = false;

    if dll_exists {
        if !runtime_core_present {
            issues.push(
                "Installed OBS plugin cannot find vocal_fast_core.dll at its configured runtime directory."
                    .into(),
            );
            needs_upgrade = true;
        }
        if let Some(inst_ver) = installed_version.as_deref()
            && inst_ver != available_version
        {
            needs_upgrade = true;
        }
        if let (Some(src), Some(m)) = (source, manifest.as_ref()) {
            if let Ok(src_hash) = sha256_file(&src.plugin_dll)
                && let Some(rec) = m
                    .files
                    .iter()
                    .find(|f| f.path == active_target.plugin_dll_path)
                && rec.sha256 != src_hash
            {
                needs_upgrade = true;
            }
            if m.runtime_dir != src.runtime_dir {
                needs_upgrade = true;
            }
        }
    } else if !plugin_bundle_present {
        issues.push(
            "Local OBS plugin binaries (vocal-fast-obs.dll / vocal_fast_core.dll) were not found."
                .into(),
        );
    }

    ObsPluginStatus {
        installed: dll_exists,
        needs_upgrade,
        obs_running,
        available_version,
        installed_version,
        active_target,
        runtime_dir,
        runtime_core_present,
        plugin_bundle_present,
        installations,
        issues,
    }
}

pub fn install_obs_plugin(
    source: &InstallSource,
    target: &InstallTarget,
) -> Result<InstallOutcome, ObsInstallError> {
    if !source.plugin_dll.is_file() {
        return Err(ObsInstallError::SourceMissing(source.plugin_dll.clone()));
    }
    if !source.data_dir.is_dir() {
        return Err(ObsInstallError::SourceMissing(source.data_dir.clone()));
    }
    let core_dll = source.runtime_dir.join(CORE_DLL_NAME);
    if !core_dll.is_file() {
        return Err(ObsInstallError::SourceMissing(core_dll));
    }

    let dest = resolve_install_target(target);
    let dll_dir = dest
        .plugin_dll_path
        .parent()
        .ok_or_else(|| ObsInstallError::InvalidTarget("plugin DLL path has no parent".into()))?;
    create_dir_mapped(dll_dir)?;
    create_dir_mapped(&dest.plugin_data_dir)?;

    let mut installed_files = Vec::new();

    // 1. Stage and atomically replace vocal-fast-obs.dll.
    let dll_hash = copy_atomic_verified(&source.plugin_dll, &dest.plugin_dll_path)?;
    installed_files.push(InstalledFileRecord {
        path: dest.plugin_dll_path.clone(),
        sha256: dll_hash,
    });

    // 2. Write runtime-pointer.json next to vocal-fast-obs.dll.
    let pointer_path = runtime_pointer_path_for(&dest);
    let pointer = RuntimePointer {
        runtime_dir: source.runtime_dir.clone(),
        data_dir: source.data_root.clone(),
        plugin_version: source.plugin_version.clone(),
    };
    let pointer_bytes = serde_json::to_vec_pretty(&pointer)?;
    let pointer_hash = write_atomic_verified(&pointer_path, &pointer_bytes)?;
    installed_files.push(InstalledFileRecord {
        path: pointer_path,
        sha256: pointer_hash,
    });

    // 3. Copy OBS plugin data assets (manifest.json, locale/*.ini).
    copy_dir_recursive(
        &source.data_dir,
        &dest.plugin_data_dir,
        &mut installed_files,
    )?;

    // 4. Write install-manifest.json for clean uninstall and integrity checks.
    let manifest_path = manifest_path_for(&dest);
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let manifest = InstallManifest {
        schema_version: INSTALL_MANIFEST_SCHEMA_VERSION,
        plugin_version: source.plugin_version.clone(),
        core_abi_major: CORE_ABI_MAJOR,
        installed_at_unix_ms: now_ms,
        runtime_dir: source.runtime_dir.clone(),
        data_dir: source.data_root.clone(),
        portable: dest.portable,
        files: installed_files,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_atomic_verified(&manifest_path, &manifest_bytes)?;

    Ok(InstallOutcome {
        installed_dll: dest.plugin_dll_path,
        installed_data_dir: dest.plugin_data_dir,
        manifest_path,
        runtime_dir: source.runtime_dir.clone(),
        portable: dest.portable,
        obs_restart_required: is_obs_running(),
        elevated: false,
        plugin_version: source.plugin_version.clone(),
    })
}

pub fn uninstall_obs_plugin(target: &InstallTarget) -> Result<UninstallOutcome, ObsInstallError> {
    let dest = resolve_install_target(target);
    let manifest_path = manifest_path_for(&dest);
    let mut removed_files = 0usize;

    if manifest_path.is_file() {
        let raw =
            fs::read_to_string(&manifest_path).map_err(|e| map_io_error(&manifest_path, e))?;
        if let Ok(manifest) = serde_json::from_str::<InstallManifest>(&raw) {
            for file in manifest.files {
                if file.path.is_file() {
                    remove_file_mapped(&file.path)?;
                    removed_files += 1;
                }
            }
        }
        remove_file_mapped(&manifest_path)?;
        removed_files += 1;
    } else {
        // Fallback when manifest was deleted: remove only our known files.
        for path in [
            dest.plugin_dll_path.clone(),
            runtime_pointer_path_for(&dest),
        ] {
            if path.is_file() {
                remove_file_mapped(&path)?;
                removed_files += 1;
            }
        }
    }

    // Prune only empty directories that belong exclusively to vocal-fast-obs.
    let _ = prune_empty_dir(&dest.plugin_data_dir.join("locale"));
    let _ = prune_empty_dir(&dest.plugin_data_dir);
    if !dest.portable {
        if let Some(bin64) = dest.plugin_dll_path.parent() {
            let _ = prune_empty_dir(bin64);
            if let Some(bin) = bin64.parent() {
                let _ = prune_empty_dir(bin);
            }
        }
        let _ = prune_empty_dir(&dest.plugin_root_dir);
    }

    Ok(UninstallOutcome {
        removed_files,
        target_dll: dest.plugin_dll_path,
        obs_restart_required: is_obs_running(),
    })
}

/// Invoke an elevated helper command via Windows UAC (`ShellExecuteExW` with
/// `"runas"`) and wait for it to exit so subsequent status refreshes observe
/// the completed installation.
#[cfg(windows)]
pub fn run_elevated_helper(exe: &Path, args: &[String]) -> Result<(), ObsInstallError> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject};
    use windows_sys::Win32::UI::Shell::{
        SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_HIDE;

    let verb: Vec<u16> = "runas\0".encode_utf16().collect();
    let file: Vec<u16> = exe
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let joined_args = args
        .iter()
        .map(|arg| quote_windows_arg(arg))
        .collect::<Vec<_>>()
        .join(" ");
    let params: Vec<u16> = joined_args.encode_utf16().chain(Some(0)).collect();

    let mut info: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
    info.cbSize = std::mem::size_of::<SHELLEXECUTEINFOW>() as u32;
    info.fMask = SEE_MASK_NOCLOSEPROCESS;
    info.lpVerb = verb.as_ptr();
    info.lpFile = file.as_ptr();
    info.lpParameters = params.as_ptr();
    info.nShow = SW_HIDE;

    let ok = unsafe { ShellExecuteExW(&mut info) };
    if ok == 0 {
        return Err(ObsInstallError::ElevationFailed(format!(
            "ShellExecuteExW(runas) failed: {}",
            io::Error::last_os_error()
        )));
    }
    if !info.hProcess.is_null() {
        const TIMEOUT_MS: u32 = 5 * 60 * 1000;
        let wait_rc = unsafe { WaitForSingleObject(info.hProcess, TIMEOUT_MS) };
        let mut exit_code: u32 = 0;
        let got_exit = if wait_rc == 0 {
            unsafe { GetExitCodeProcess(info.hProcess, &mut exit_code) != 0 }
        } else {
            false
        };
        unsafe { CloseHandle(info.hProcess) };
        if wait_rc != 0 {
            return Err(ObsInstallError::ElevationFailed(format!(
                "timed out or failed waiting for elevated helper (wait_rc={wait_rc})"
            )));
        }
        if !got_exit {
            return Err(ObsInstallError::ElevationFailed(format!(
                "GetExitCodeProcess failed: {}",
                io::Error::last_os_error()
            )));
        }
        if exit_code != 0 {
            return Err(ObsInstallError::ElevationFailed(format!(
                "elevated helper exited with code {exit_code}"
            )));
        }
    }
    Ok(())
}

/// Escape one command-line argument according to Windows `CommandLineToArgvW`
/// rules, including doubling backslashes that immediately precede quotes or the
/// closing quote.
#[cfg(windows)]
fn quote_windows_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        return arg.to_owned();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..backslashes * 2 + 1 {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            _ => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(ch);
            }
        }
    }
    for _ in 0..backslashes * 2 {
        out.push('\\');
    }
    out.push('"');
    out
}

#[cfg(not(windows))]
pub fn run_elevated_helper(_exe: &Path, _args: &[String]) -> Result<(), ObsInstallError> {
    Err(ObsInstallError::ElevationFailed(
        "Windows UAC elevation is unavailable on this platform".into(),
    ))
}

fn manifest_path_for(dest: &ObsInstallation) -> PathBuf {
    dest.plugin_data_dir.join(INSTALL_MANIFEST_NAME)
}

fn runtime_pointer_path_for(dest: &ObsInstallation) -> PathBuf {
    dest.plugin_dll_path
        .parent()
        .unwrap_or(&dest.plugin_root_dir)
        .join(RUNTIME_POINTER_NAME)
}

fn copy_dir_recursive(
    src_dir: &Path,
    dst_dir: &Path,
    records: &mut Vec<InstalledFileRecord>,
) -> Result<(), ObsInstallError> {
    create_dir_mapped(dst_dir)?;
    for entry in fs::read_dir(src_dir).map_err(|e| map_io_error(src_dir, e))? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst_dir.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path, records)?;
        } else if src_path.is_file() {
            let hash = copy_atomic_verified(&src_path, &dst_path)?;
            records.push(InstalledFileRecord {
                path: dst_path,
                sha256: hash,
            });
        }
    }
    Ok(())
}

fn copy_atomic_verified(src: &Path, dst: &Path) -> Result<String, ObsInstallError> {
    let parent = dst
        .parent()
        .ok_or_else(|| ObsInstallError::InvalidTarget(dst.display().to_string()))?;
    create_dir_mapped(parent)?;
    let tmp_name = format!(
        ".{}.tmp-{}",
        dst.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id()
    );
    let tmp_path = parent.join(tmp_name);
    let copy_result = (|| -> Result<String, ObsInstallError> {
        let mut reader = fs::File::open(src).map_err(|e| map_io_error(src, e))?;
        let mut writer = fs::File::create(&tmp_path).map_err(|e| map_io_error(&tmp_path, e))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0_u8; 64 * 1024];
        loop {
            let n = io::Read::read(&mut reader, &mut buf).map_err(|e| map_io_error(src, e))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            io::Write::write_all(&mut writer, &buf[..n]).map_err(|e| map_io_error(&tmp_path, e))?;
        }
        writer.sync_all().map_err(|e| map_io_error(&tmp_path, e))?;
        drop(writer);
        let expected_hash = format!("{:x}", hasher.finalize());
        replace_file(&tmp_path, dst)?;
        Ok(expected_hash)
    })();
    if copy_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    copy_result
}

fn write_atomic_verified(dst: &Path, bytes: &[u8]) -> Result<String, ObsInstallError> {
    let expected_hash = sha256_bytes(bytes);
    let parent = dst
        .parent()
        .ok_or_else(|| ObsInstallError::InvalidTarget(dst.display().to_string()))?;
    create_dir_mapped(parent)?;
    let tmp_name = format!(
        ".{}.tmp-{}",
        dst.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id()
    );
    let tmp_path = parent.join(tmp_name);
    fs::write(&tmp_path, bytes).map_err(|e| map_io_error(&tmp_path, e))?;
    if let Err(err) = replace_file(&tmp_path, dst) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    let actual_hash = sha256_file(dst).map_err(|e| map_io_error(dst, e))?;
    if actual_hash != expected_hash {
        return Err(ObsInstallError::Io(io::Error::other(format!(
            "checksum mismatch after writing '{}'",
            dst.display()
        ))));
    }
    Ok(actual_hash)
}

fn replace_file(tmp_path: &Path, dst: &Path) -> Result<(), ObsInstallError> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
        };
        let src_w: Vec<u16> = tmp_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let dst_w: Vec<u16> = dst
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let ok = unsafe {
            MoveFileExW(
                src_w.as_ptr(),
                dst_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(map_io_error(dst, io::Error::last_os_error()))
        }
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp_path, dst).map_err(|e| map_io_error(dst, e))
    }
}

fn create_dir_mapped(path: &Path) -> Result<(), ObsInstallError> {
    fs::create_dir_all(path).map_err(|e| map_io_error(path, e))
}

fn remove_file_mapped(path: &Path) -> Result<(), ObsInstallError> {
    fs::remove_file(path).map_err(|e| map_io_error(path, e))
}

fn prune_empty_dir(path: &Path) -> io::Result<()> {
    if path.is_dir() && fs::read_dir(path)?.next().is_none() {
        fs::remove_dir(path)?;
    }
    Ok(())
}

fn map_io_error(path: &Path, err: io::Error) -> ObsInstallError {
    // Win32 ERROR_SHARING_VIOLATION (32) or ERROR_LOCK_VIOLATION (33)
    if matches!(err.raw_os_error(), Some(32 | 33))
        || (err.kind() == io::ErrorKind::PermissionDenied
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
            && is_obs_running())
    {
        return ObsInstallError::ObsRunningLocked {
            path: path.to_path_buf(),
        };
    }
    if err.kind() == io::ErrorKind::PermissionDenied {
        return ObsInstallError::PermissionDenied {
            path: path.to_path_buf(),
            message: err.to_string(),
        };
    }
    ObsInstallError::Io(err)
}

fn sha256_file(path: &Path) -> io::Result<String> {
    use std::io::Read as _;
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok(out)
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::ObsInstallKind;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(prefix: &str) -> Self {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path =
                std::env::temp_dir().join(format!("{prefix}-{}-{stamp}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_source(root: &Path) -> InstallSource {
        let src_dir = root.join("src");
        let data_dir = src_dir.join("data");
        let runtime_dir = root.join("runtime");
        fs::create_dir_all(data_dir.join("locale")).unwrap();
        fs::create_dir_all(&runtime_dir).unwrap();

        let plugin_dll = src_dir.join("vocal_fast_obs.dll");
        fs::write(&plugin_dll, b"fake-plugin-dll-v1").unwrap();
        fs::write(
            data_dir.join("manifest.json"),
            br#"{"id":"vocal-fast-obs"}"#,
        )
        .unwrap();
        fs::write(data_dir.join("locale").join("en-US.ini"), b"Key=\"Val\"").unwrap();
        fs::write(runtime_dir.join(CORE_DLL_NAME), b"fake-core-dll").unwrap();

        InstallSource {
            plugin_dll,
            data_dir,
            runtime_dir,
            data_root: Some(root.join("shared-data")),
            plugin_version: "0.2.0".into(),
        }
    }

    #[test]
    fn portable_obs_directory_install_status_upgrade_and_clean_uninstall() {
        let dir = TestDir::new("vocal-obs-install-portable");
        let obs_root = dir.0.join("obs-portable");
        fs::create_dir_all(obs_root.join("bin").join("64bit")).unwrap();
        fs::write(obs_root.join("bin").join("64bit").join("obs64.exe"), b"obs").unwrap();
        fs::write(obs_root.join("portable_mode.txt"), b"").unwrap();
        // Pre-existing unrelated OBS plugin file that uninstall must NEVER touch.
        let other_plugin = obs_root.join("obs-plugins").join("64bit").join("other.dll");
        fs::create_dir_all(other_plugin.parent().unwrap()).unwrap();
        fs::write(&other_plugin, b"other").unwrap();

        let mut source = make_source(&dir.0);
        let target = InstallTarget::Directory(obs_root.clone());

        let resolved = resolve_install_target(&target);
        assert_eq!(resolved.kind, ObsInstallKind::PortableDirectory);
        assert!(resolved.portable);
        assert_eq!(
            resolved.plugin_dll_path,
            obs_root
                .join("obs-plugins")
                .join("64bit")
                .join("vocal-fast-obs.dll")
        );

        let outcome = install_obs_plugin(&source, &target).unwrap();
        assert!(outcome.portable);
        assert!(outcome.installed_dll.is_file());
        assert!(
            outcome
                .installed_dll
                .parent()
                .unwrap()
                .join(RUNTIME_POINTER_NAME)
                .is_file()
        );
        assert!(outcome.installed_data_dir.join("manifest.json").is_file());
        assert!(
            outcome
                .installed_data_dir
                .join("locale")
                .join("en-US.ini")
                .is_file()
        );

        let status = inspect_obs_plugin_status(Some(&source), &target);
        assert!(status.installed);
        assert!(!status.needs_upgrade);
        assert!(status.runtime_core_present);
        assert_eq!(status.installed_version.as_deref(), Some("0.2.0"));

        // Bump version to verify upgrade detection.
        source.plugin_version = "0.3.0".into();
        let upgrade_status = inspect_obs_plugin_status(Some(&source), &target);
        assert!(upgrade_status.needs_upgrade);

        // Uninstall must remove all our files while leaving unrelated OBS files intact.
        let removed = uninstall_obs_plugin(&target).unwrap();
        assert!(removed.removed_files >= 5);
        assert!(!outcome.installed_dll.exists());
        assert!(!outcome.manifest_path.exists());
        assert!(other_plugin.is_file());
    }

    #[test]
    fn custom_plugin_root_uses_standard_plugin_folder_layout() {
        let dir = TestDir::new("vocal-obs-install-standard");
        let plugins_root = dir.0.join("plugins");
        let source = make_source(&dir.0);
        let target = InstallTarget::Directory(plugins_root.clone());

        let outcome = install_obs_plugin(&source, &target).unwrap();
        assert!(!outcome.portable);
        assert_eq!(
            outcome.installed_dll,
            plugins_root
                .join("vocal-fast-obs")
                .join("bin")
                .join("64bit")
                .join("vocal-fast-obs.dll")
        );
        assert_eq!(
            outcome.installed_data_dir,
            plugins_root.join("vocal-fast-obs").join("data")
        );

        let removed = uninstall_obs_plugin(&target).unwrap();
        assert!(removed.removed_files >= 5);
        assert!(!plugins_root.join("vocal-fast-obs").exists());
    }
}
