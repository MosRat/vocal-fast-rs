//! Dynamic discovery and safe loading of external `vocal_fast_core.dll`.
//!
//! Uses `AddDllDirectory` + `LoadLibraryExW` with
//! `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` so
//! `vocal_fast_core.dll` resolves its sibling DirectML/TensorRT DLLs under
//! `obs64.exe`'s hardened DLL search policy.

use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex};

use serde::Deserialize;

use crate::obs_ffi::{LOG_DEBUG, LOG_ERROR, LOG_INFO, LOG_WARNING, obs_log};
use crate::vf_abi::{
    VF_CORE_ABI_MAJOR, VfCore, VfCoreApi, VfCoreConfig, VfCoreGetApiFn,
    VfSessionRecalibratePitchFn, VfSessionSetControlsJsonFn, VfStatus,
};

const CORE_DLL_NAME: &str = "vocal_fast_core.dll";
const POINTER_FILE_NAME: &str = "runtime-pointer.json";
const ENV_CORE_DIR: &str = "VOCAL_FAST_CORE_DIR";

const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleExW(flags: u32, addr: *const c_void, out: *mut *mut c_void) -> i32;
    fn GetModuleFileNameW(module: *mut c_void, buf: *mut u16, size: u32) -> u32;
    fn AddDllDirectory(dir: *const u16) -> *mut c_void;
    fn RemoveDllDirectory(cookie: *mut c_void) -> i32;
    fn LoadLibraryExW(path: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn GetLastError() -> u32;
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RuntimePointer {
    runtime_dir: String,
    #[serde(default)]
    data_dir: Option<String>,
}

pub struct LoadedCore {
    pub api: VfCoreApi,
    pub session_set_controls_json: Option<VfSessionSetControlsJsonFn>,
    pub session_recalibrate_pitch: Option<VfSessionRecalibratePitchFn>,
    pub core: *mut VfCore,
    pub runtime_dir: PathBuf,
    module_handle: *mut c_void,
    dll_dir_cookie: *mut c_void,
}

unsafe impl Send for LoadedCore {}
unsafe impl Sync for LoadedCore {}

impl Drop for LoadedCore {
    fn drop(&mut self) {
        unsafe {
            if !self.core.is_null() {
                (self.api.core_destroy)(self.core);
                self.core = ptr::null_mut();
            }
            if !self.module_handle.is_null() {
                FreeLibrary(self.module_handle);
                self.module_handle = ptr::null_mut();
            }
            if !self.dll_dir_cookie.is_null() {
                RemoveDllDirectory(self.dll_dir_cookie);
                self.dll_dir_cookie = ptr::null_mut();
            }
        }
        obs_log(LOG_INFO, "unloaded vocal_fast_core.dll");
    }
}

struct CoreState {
    loaded: Option<Arc<LoadedCore>>,
    last_error: Option<String>,
}

static CORE_STATE: Mutex<CoreState> = Mutex::new(CoreState {
    loaded: None,
    last_error: None,
});

unsafe extern "C" fn core_log_bridge(level: i32, message: *const c_char, _user_data: *mut c_void) {
    if message.is_null() {
        return;
    }
    let obs_level = match level {
        0 => LOG_ERROR,
        1 => LOG_WARNING,
        2 => LOG_INFO,
        _ => LOG_DEBUG,
    };
    if let Ok(text) = unsafe { CStr::from_ptr(message) }.to_str() {
        obs_log(obs_level, text);
    }
}

pub fn init_core() {
    let mut guard = CORE_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.loaded.is_some() {
        return;
    }
    match try_load_core() {
        Ok(loaded) => {
            obs_log(
                LOG_INFO,
                &format!(
                    "loaded {CORE_DLL_NAME} from '{}' (ABI {}.{})",
                    loaded.runtime_dir.display(),
                    loaded.api.abi_major,
                    loaded.api.abi_minor
                ),
            );
            guard.last_error = None;
            guard.loaded = Some(Arc::new(loaded));
        }
        Err(message) => {
            obs_log(LOG_WARNING, &message);
            guard.last_error = Some(message);
        }
    }
}

pub fn shutdown_core() {
    let loaded = {
        let mut guard = CORE_STATE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Take the Arc out before releasing the mutex so `core_destroy` and
        // `FreeLibrary` never execute under `CORE_STATE`.
        guard.loaded.take()
    };
    drop(loaded);
}

pub fn acquire_core() -> Result<Arc<LoadedCore>, String> {
    let guard = CORE_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(loaded) = guard.loaded.as_ref() {
        Ok(Arc::clone(loaded))
    } else {
        Err(guard
            .last_error
            .clone()
            .unwrap_or_else(|| "Vocal Fast runtime is not loaded".to_owned()))
    }
}

pub fn with_core<R>(f: impl FnOnce(Result<(&VfCoreApi, *mut VfCore), &str>) -> R) -> R {
    let snapshot = {
        let guard = CORE_STATE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(loaded) = guard.loaded.as_ref() {
            Ok(Arc::clone(loaded))
        } else {
            Err(guard
                .last_error
                .clone()
                .unwrap_or_else(|| "Vocal Fast runtime is not loaded".to_owned()))
        }
    };
    match snapshot {
        Ok(loaded) => f(Ok((&loaded.api, loaded.core))),
        Err(msg) => f(Err(&msg)),
    }
}

fn try_load_core() -> Result<LoadedCore, String> {
    let (runtime_dir, data_dir) = discover_runtime_dir()?;
    let dll_path = runtime_dir.join(CORE_DLL_NAME);
    if !dll_path.is_file() {
        return Err(format!(
            "Vocal Fast core DLL not found at '{}'. Reinstall the OBS plugin from Vocal Fast.",
            dll_path.display()
        ));
    }

    let wide_dir: Vec<u16> = runtime_dir
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let cookie = unsafe { AddDllDirectory(wide_dir.as_ptr()) };

    let wide_dll: Vec<u16> = dll_path
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let handle = unsafe {
        LoadLibraryExW(
            wide_dll.as_ptr(),
            ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    };
    if handle.is_null() {
        let err = unsafe { GetLastError() };
        if !cookie.is_null() {
            unsafe { RemoveDllDirectory(cookie) };
        }
        return Err(format!(
            "failed to load '{}' (Win32 error {err})",
            dll_path.display()
        ));
    }

    let sym = unsafe { GetProcAddress(handle, c"vf_core_get_api".as_ptr().cast::<u8>()) };
    if sym.is_null() {
        unsafe {
            FreeLibrary(handle);
            if !cookie.is_null() {
                RemoveDllDirectory(cookie);
            }
        }
        return Err(format!(
            "'{}' does not export vf_core_get_api",
            dll_path.display()
        ));
    }

    let get_api: VfCoreGetApiFn = unsafe { std::mem::transmute(sym) };
    let mut api = std::mem::MaybeUninit::<VfCoreApi>::zeroed();
    let status = unsafe { get_api(VF_CORE_ABI_MAJOR, api.as_mut_ptr()) };
    if status != VfStatus::Ok {
        unsafe {
            FreeLibrary(handle);
            if !cookie.is_null() {
                RemoveDllDirectory(cookie);
            }
        }
        return Err(format!(
            "vocal_fast_core.dll ABI handshake failed (status={status:?}; expected ABI major {VF_CORE_ABI_MAJOR})"
        ));
    }
    let api = unsafe { api.assume_init() };
    if (api.struct_size as usize) < std::mem::size_of::<VfCoreApi>() {
        unsafe {
            FreeLibrary(handle);
            if !cookie.is_null() {
                RemoveDllDirectory(cookie);
            }
        }
        return Err(format!(
            "vocal_fast_core.dll returned incompatible VfCoreApi struct_size={}",
            api.struct_size
        ));
    }

    let data_cstr = data_dir
        .as_deref()
        .and_then(|s| std::ffi::CString::new(s).ok());
    let core_cfg = VfCoreConfig {
        data_dir_utf8: data_cstr
            .as_ref()
            .map_or(ptr::null(), |value| value.as_ptr()),
        log_callback: Some(core_log_bridge),
        log_user_data: ptr::null_mut(),
    };
    let mut core: *mut VfCore = ptr::null_mut();
    let create_status = unsafe { (api.core_create)(&core_cfg, &mut core) };
    if create_status != VfStatus::Ok || core.is_null() {
        unsafe {
            FreeLibrary(handle);
            if !cookie.is_null() {
                RemoveDllDirectory(cookie);
            }
        }
        return Err(format!(
            "vocal_fast_core.dll core_create failed (status={create_status:?})"
        ));
    }

    let set_controls_json_sym = unsafe {
        GetProcAddress(
            handle,
            c"vf_core_session_set_controls_json".as_ptr().cast::<u8>(),
        )
    };
    let session_set_controls_json: Option<VfSessionSetControlsJsonFn> = if set_controls_json_sym
        .is_null()
    {
        None
    } else {
        Some(unsafe {
            std::mem::transmute::<*mut c_void, VfSessionSetControlsJsonFn>(set_controls_json_sym)
        })
    };

    let recalibrate_pitch_sym = unsafe {
        GetProcAddress(
            handle,
            c"vf_core_session_recalibrate_pitch".as_ptr().cast::<u8>(),
        )
    };
    let session_recalibrate_pitch: Option<VfSessionRecalibratePitchFn> = if recalibrate_pitch_sym
        .is_null()
    {
        None
    } else {
        Some(unsafe {
            std::mem::transmute::<*mut c_void, VfSessionRecalibratePitchFn>(recalibrate_pitch_sym)
        })
    };

    Ok(LoadedCore {
        api,
        session_set_controls_json,
        session_recalibrate_pitch,
        core,
        runtime_dir,
        module_handle: handle,
        dll_dir_cookie: cookie,
    })
}

fn discover_runtime_dir() -> Result<(PathBuf, Option<String>), String> {
    if let Ok(env_dir) = std::env::var(ENV_CORE_DIR) {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let dir = PathBuf::from(trimmed);
            if dir.join(CORE_DLL_NAME).is_file() {
                return Ok((dir, None));
            }
        }
    }

    let plugin_dir =
        self_dir().ok_or_else(|| "unable to determine vocal-fast-obs.dll directory".to_owned())?;

    let pointer_path = plugin_dir.join(POINTER_FILE_NAME);
    if pointer_path.is_file() {
        let raw = std::fs::read_to_string(&pointer_path).map_err(|e| {
            format!(
                "failed to read runtime pointer '{}': {e}",
                pointer_path.display()
            )
        })?;
        let pointer: RuntimePointer = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid runtime pointer '{}': {e}", pointer_path.display()))?;
        return Ok((PathBuf::from(pointer.runtime_dir), pointer.data_dir));
    }

    // Portable/standalone fallback: core DLL sitting next to the OBS plugin DLL.
    if plugin_dir.join(CORE_DLL_NAME).is_file() {
        return Ok((plugin_dir, None));
    }

    Err(format!(
        "missing {POINTER_FILE_NAME} or sibling {CORE_DLL_NAME} next to '{}'. Use Vocal Fast -> OBS Integration to install/repair the plugin.",
        plugin_dir.display()
    ))
}

fn self_dir() -> Option<PathBuf> {
    let mut handle: *mut c_void = ptr::null_mut();
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            self_dir as *const c_void,
            &mut handle,
        )
    };
    if ok == 0 || handle.is_null() {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(handle, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let path = PathBuf::from(String::from_utf16_lossy(&buf[..len]));
    path.parent().map(PathBuf::from)
}
