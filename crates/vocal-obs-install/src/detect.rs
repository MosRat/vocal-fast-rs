//! OBS Studio installation discovery (Registry, default Program Files, Steam,
//! Scoop, and portable-mode detection).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde::Serialize;

pub const PLUGIN_ID: &str = "vocal-fast-obs";
pub const PLUGIN_DLL_NAME: &str = "vocal-fast-obs.dll";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ObsInstallKind {
    StandardProgramData,
    PortableDirectory,
    CustomDirectory,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ObsInstallation {
    pub id: String,
    pub label: String,
    pub kind: ObsInstallKind,
    pub obs_root: Option<PathBuf>,
    pub portable: bool,
    pub plugin_dll_path: PathBuf,
    pub plugin_data_dir: PathBuf,
    pub plugin_root_dir: PathBuf,
}

impl ObsInstallation {
    pub fn standard_program_data(obs_root: Option<PathBuf>, label: impl Into<String>) -> Self {
        let program_data = program_data_dir();
        let plugin_root_dir = program_data
            .join("obs-studio")
            .join("plugins")
            .join(PLUGIN_ID);
        Self {
            id: "standard-programdata".into(),
            label: label.into(),
            kind: ObsInstallKind::StandardProgramData,
            obs_root,
            portable: false,
            plugin_dll_path: plugin_root_dir
                .join("bin")
                .join("64bit")
                .join(PLUGIN_DLL_NAME),
            plugin_data_dir: plugin_root_dir.join("data"),
            plugin_root_dir,
        }
    }

    pub fn from_obs_directory(obs_root: PathBuf, source_label: &str) -> Self {
        let portable = is_portable_obs_dir(&obs_root);
        if portable {
            Self::portable_in_directory(obs_root, format!("OBS Studio ({source_label} · Portable)"))
        } else {
            Self::standard_program_data(
                Some(obs_root.clone()),
                format!("OBS Studio ({source_label} · Standard)"),
            )
        }
    }

    pub fn portable_in_directory(obs_root: PathBuf, label: impl Into<String>) -> Self {
        let id = format!("portable:{}", normalize_key(&obs_root));
        Self {
            id,
            label: label.into(),
            kind: ObsInstallKind::PortableDirectory,
            plugin_dll_path: obs_root
                .join("obs-plugins")
                .join("64bit")
                .join(PLUGIN_DLL_NAME),
            plugin_data_dir: obs_root.join("data").join("obs-plugins").join(PLUGIN_ID),
            plugin_root_dir: obs_root.clone(),
            obs_root: Some(obs_root),
            portable: true,
        }
    }

    pub fn custom_directory(dir: PathBuf) -> Self {
        if looks_like_obs_root(&dir) && is_portable_obs_dir(&dir) {
            return Self::portable_in_directory(dir, "OBS Studio (Custom · Portable)");
        }
        if looks_like_obs_root(&dir) {
            // Explicit custom OBS directory installs directly into its obs-plugins
            // layout so users targeting a specific OBS copy get deterministic placement.
            let id = format!("custom:{}", normalize_key(&dir));
            return Self {
                id,
                label: format!("OBS Studio (Custom · {})", dir.display()),
                kind: ObsInstallKind::CustomDirectory,
                plugin_dll_path: dir.join("obs-plugins").join("64bit").join(PLUGIN_DLL_NAME),
                plugin_data_dir: dir.join("data").join("obs-plugins").join(PLUGIN_ID),
                plugin_root_dir: dir.clone(),
                obs_root: Some(dir),
                portable: true,
            };
        }
        // Treat a non-OBS root directory as a standard plugin root (like ProgramData\obs-studio\plugins).
        let plugin_root_dir = if dir
            .file_name()
            .is_some_and(|name| name.eq_ignore_ascii_case(PLUGIN_ID))
        {
            dir.clone()
        } else {
            dir.join(PLUGIN_ID)
        };
        Self {
            id: format!("custom:{}", normalize_key(&plugin_root_dir)),
            label: format!("Custom Plugin Directory ({})", plugin_root_dir.display()),
            kind: ObsInstallKind::CustomDirectory,
            obs_root: None,
            portable: false,
            plugin_dll_path: plugin_root_dir
                .join("bin")
                .join("64bit")
                .join(PLUGIN_DLL_NAME),
            plugin_data_dir: plugin_root_dir.join("data"),
            plugin_root_dir,
        }
    }
}

pub fn program_data_dir() -> PathBuf {
    std::env::var_os("ProgramData")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"))
}

pub fn looks_like_obs_root(dir: &Path) -> bool {
    dir.join("bin").join("64bit").join("obs64.exe").is_file()
        || dir.join("bin").join("64bit").join("obs.dll").is_file()
}

pub fn is_portable_obs_dir(obs_root: &Path) -> bool {
    obs_root.join("portable_mode.txt").is_file() || obs_root.join("portable_mode").is_file()
}

/// Discover OBS Studio installations across Windows Registry, Program Files,
/// Steam libraries, Scoop, and PATH.
pub fn detect_obs_installations() -> Vec<ObsInstallation> {
    let mut results = Vec::new();
    let mut seen_targets = HashSet::<String>::new();
    let mut candidates: Vec<(PathBuf, &'static str)> = Vec::new();

    if let Ok(explicit) = std::env::var("OBS_STUDIO_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            candidates.push((PathBuf::from(trimmed), "Environment"));
        }
    }

    #[cfg(windows)]
    {
        for reg_path in read_obs_registry_paths() {
            candidates.push((reg_path, "Registry"));
        }
    }

    candidates.push((
        PathBuf::from(r"C:\Program Files\obs-studio"),
        "Program Files",
    ));
    for steam_obs in detect_steam_obs_paths() {
        candidates.push((steam_obs, "Steam"));
    }
    for scoop_obs in detect_scoop_obs_paths() {
        candidates.push((scoop_obs, "Scoop"));
    }
    if let Some(path_obs) = detect_obs_from_path_env() {
        candidates.push((path_obs, "PATH"));
    }

    let mut seen_roots = HashSet::<String>::new();
    for (root, source) in candidates {
        if !looks_like_obs_root(&root) {
            continue;
        }
        let root_key = normalize_key(&root);
        if !seen_roots.insert(root_key) {
            continue;
        }
        let install = ObsInstallation::from_obs_directory(root, source);
        let dll_key = normalize_key(&install.plugin_dll_path);
        if seen_targets.insert(dll_key) {
            results.push(install);
        }
    }

    // Always include the standard ProgramData target if not already present so
    // users can pre-install for standard OBS even before installing OBS.
    let standard = ObsInstallation::standard_program_data(
        None,
        "Standard OBS Studio (%ProgramData%\\obs-studio\\plugins)",
    );
    let std_key = normalize_key(&standard.plugin_dll_path);
    if seen_targets.insert(std_key) {
        results.push(standard);
    }

    results
}

fn detect_scoop_obs_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(scoop) = std::env::var_os("SCOOP") {
        paths.push(
            PathBuf::from(scoop)
                .join("apps")
                .join("obs-studio")
                .join("current"),
        );
    }
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        paths.push(
            PathBuf::from(profile)
                .join("scoop")
                .join("apps")
                .join("obs-studio")
                .join("current"),
        );
    }
    paths.push(PathBuf::from(
        r"C:\ProgramData\scoop\apps\obs-studio\current",
    ));
    paths.push(PathBuf::from(r"D:\Scoop\apps\obs-studio\current"));
    paths
}

fn detect_steam_obs_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let default_steam = PathBuf::from(r"C:\Program Files (x86)\Steam");
    paths.push(
        default_steam
            .join("steamapps")
            .join("common")
            .join("OBS Studio"),
    );

    let vdf = default_steam.join("steamapps").join("libraryfolders.vdf");
    if let Ok(contents) = std::fs::read_to_string(vdf) {
        for line in contents.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("\"path\"")
                && let Some(raw) = trimmed.split('"').nth(3)
            {
                let lib = PathBuf::from(raw.replace("\\\\", "\\"));
                paths.push(lib.join("steamapps").join("common").join("OBS Studio"));
            }
        }
    }
    paths
}

fn detect_obs_from_path_env() -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let exe = dir.join("obs64.exe");
        if exe.is_file() {
            let resolved = std::fs::canonicalize(&exe).unwrap_or(exe);
            // Expected layout: <obs_root>/bin/64bit/obs64.exe
            if let Some(root) = resolved
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent)
                && looks_like_obs_root(root)
            {
                return Some(root.to_path_buf());
            }
        }
    }
    None
}

#[cfg(windows)]
fn read_obs_registry_paths() -> Vec<PathBuf> {
    use windows_sys::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_READ, REG_SZ, RegCloseKey, RegOpenKeyExW,
        RegQueryValueExW,
    };

    let subkey: Vec<u16> = "SOFTWARE\\OBS Studio"
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let mut found = Vec::new();

    for root in [HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER] {
        let mut hkey: HKEY = std::ptr::null_mut();
        let rc = unsafe { RegOpenKeyExW(root, subkey.as_ptr(), 0, KEY_READ, &mut hkey) };
        if rc != 0 || hkey.is_null() {
            continue;
        }
        let mut value_type: u32 = 0;
        let mut buf = vec![0u16; 1024];
        let mut byte_len = (buf.len() * 2) as u32;
        let qrc = unsafe {
            RegQueryValueExW(
                hkey,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut value_type,
                buf.as_mut_ptr().cast::<u8>(),
                &mut byte_len,
            )
        };
        unsafe { RegCloseKey(hkey) };
        if qrc == 0 && value_type == REG_SZ && byte_len >= 2 {
            let u16_len = (byte_len as usize) / 2;
            let trimmed_len = buf[..u16_len]
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(u16_len);
            let s = String::from_utf16_lossy(&buf[..trimmed_len]);
            if !s.trim().is_empty() {
                found.push(PathBuf::from(s.trim()));
            }
        }
    }
    found
}

/// Detect whether `obs64.exe` is currently running. Used only to warn the user
/// or detect locked DLL upgrades — Vocal Fast never kills OBS.
#[cfg(windows)]
pub fn is_obs_running() -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };

    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE || snapshot.is_null() {
        return false;
    }
    let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
    entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
    let mut running = false;
    if unsafe { Process32FirstW(snapshot, &mut entry) } != 0 {
        loop {
            let len = entry
                .szExeFile
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szExeFile.len());
            let name = String::from_utf16_lossy(&entry.szExeFile[..len]);
            if name.eq_ignore_ascii_case("obs64.exe") || name.eq_ignore_ascii_case("obs32.exe") {
                running = true;
                break;
            }
            if unsafe { Process32NextW(snapshot, &mut entry) } == 0 {
                break;
            }
        }
    }
    unsafe { CloseHandle(snapshot) };
    running
}

#[cfg(not(windows))]
pub fn is_obs_running() -> bool {
    false
}

fn normalize_key(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
}
