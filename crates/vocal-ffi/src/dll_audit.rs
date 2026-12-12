//! Runtime same-name DLL conflict detection.
//!
//! Phase 0 empirical validation established that on Windows, if another OBS
//! plugin preloads a DLL with the same basename (such as `DirectML.dll`) before
//! `vocal_fast_core.dll`, the Windows loader reuses that already-loaded module
//! by basename. Inspecting loaded module paths lets the core surface clear
//! diagnostics instead of opaque runtime failures.

use serde::Serialize;
use std::path::{Path, PathBuf};

use crate::abi::VfLogLevel;
use crate::logging::HostLogger;

const WATCHED_RUNTIME_DLLS: &[&str] = &[
    "DirectML.dll",
    #[cfg(feature = "tensorrt-rtx")]
    vocal_runtime::TENSORRT_RUNTIME_DLL,
];

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RuntimeDllStatus {
    pub name: String,
    pub loaded: bool,
    pub loaded_path: Option<String>,
    pub expected_dir: Option<String>,
    pub conflict: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RuntimeDllAudit {
    pub core_module_dir: Option<String>,
    pub any_conflict: bool,
    pub modules: Vec<RuntimeDllStatus>,
}

pub(crate) fn inspect_runtime_dlls(logger: &HostLogger) -> RuntimeDllAudit {
    let core_dir = current_module_dir();
    let expected_dir = core_dir.as_ref().map(|p| p.display().to_string());
    let mut modules = Vec::with_capacity(WATCHED_RUNTIME_DLLS.len());
    let mut any_conflict = false;

    for &name in WATCHED_RUNTIME_DLLS {
        let loaded_path = loaded_module_path(name);
        let conflict = match (&loaded_path, &core_dir) {
            (Some(actual), Some(expected)) => !same_parent_dir(actual, expected),
            _ => false,
        };
        if conflict {
            any_conflict = true;
            if let (Some(actual), Some(expected)) = (&loaded_path, &core_dir) {
                logger.log(
                    VfLogLevel::Warn,
                    &format!(
                        "runtime DLL conflict detected for {name}: host process already loaded '{}' instead of expected directory '{}'",
                        actual.display(),
                        expected.display()
                    ),
                );
            }
        }
        modules.push(RuntimeDllStatus {
            name: name.to_owned(),
            loaded: loaded_path.is_some(),
            loaded_path: loaded_path.map(|p| p.display().to_string()),
            expected_dir: expected_dir.clone(),
            conflict,
        });
    }

    RuntimeDllAudit {
        core_module_dir: expected_dir,
        any_conflict,
        modules,
    }
}

fn same_parent_dir(file_path: &Path, expected_dir: &Path) -> bool {
    let Some(parent) = file_path.parent() else {
        return false;
    };
    let normalize = |p: &Path| {
        std::fs::canonicalize(p)
            .unwrap_or_else(|_| p.to_path_buf())
            .to_string_lossy()
            .to_ascii_lowercase()
    };
    normalize(parent) == normalize(expected_dir)
}

#[cfg(windows)]
fn current_module_dir() -> Option<PathBuf> {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };

    let mut module: HMODULE = std::ptr::null_mut();
    let addr = current_module_dir as *const () as *const u16;
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr,
            &mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let path = PathBuf::from(String::from_utf16_lossy(&buf[..len]));
    path.parent().map(Path::to_path_buf)
}

#[cfg(not(windows))]
fn current_module_dir() -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn loaded_module_path(name: &str) -> Option<PathBuf> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};

    let wide: Vec<u16> = OsStr::new(name)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let module = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if module.is_null() {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(&buf[..len])))
}

#[cfg(not(windows))]
fn loaded_module_path(_name: &str) -> Option<PathBuf> {
    None
}
