//! Versioned C ABI core library (`vocal_fast_core.dll`).
//!
//! Designed to be loaded dynamically by host frontends (such as the thin OBS
//! Studio audio filter plugin `vocal-fast-obs.dll`) via `LoadLibraryExW` +
//! `vf_core_get_api`.
//!
//! Safety invariants:
//! - Never registers a `#[global_allocator]` (uses host/system allocator).
//! - Never calls `tracing_subscriber::init()` globally (bridges logs via a
//!   scoped subscriber to the host's `VfLogCallback`).
//! - Every `extern "C"` entry point catches Rust unwinds and returns
//!   `VfStatus::Panic` instead of unwinding across the FFI boundary.

pub mod abi;
mod core;
mod dll_audit;
mod logging;
mod session;

use std::ffi::{CStr, CString, c_char};
use std::path::PathBuf;
use std::sync::Arc;

use crate::abi::{
    VF_CORE_ABI_MAJOR, VF_CORE_ABI_MINOR, VfConversionControls, VfCore, VfCoreApi, VfCoreConfig,
    VfProcessReport, VfSession, VfSessionStatus, VfStatus,
};
use crate::core::CoreInner;
use crate::logging::HostLogger;
use crate::session::{LiveControlsJson, SessionConfigJson, SessionInner};

/// Primary versioned entry point resolved via `GetProcAddress`.
///
/// # Safety
/// `out_api` must be a valid writable pointer to a `VfCoreApi` struct.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vf_core_get_api(abi_major: u32, out_api: *mut VfCoreApi) -> VfStatus {
    catch_ffi(|| {
        if out_api.is_null() {
            return VfStatus::InvalidArg;
        }
        if abi_major != VF_CORE_ABI_MAJOR {
            return VfStatus::AbiMismatch;
        }
        let api = VfCoreApi {
            abi_major: VF_CORE_ABI_MAJOR,
            abi_minor: VF_CORE_ABI_MINOR,
            struct_size: std::mem::size_of::<VfCoreApi>() as u32,
            _reserved: 0,
            core_create,
            core_destroy,
            core_list_models_json,
            core_list_backends_json,
            core_check_runtime_dlls_json,
            string_free,
            session_create,
            session_destroy,
            session_configure_async,
            session_set_controls,
            session_stop,
            session_process_planar,
            session_process_interleaved,
            session_get_status,
            session_get_status_json,
        };
        unsafe {
            out_api.write(api);
        }
        VfStatus::Ok
    })
}

fn catch_ffi(f: impl FnOnce() -> VfStatus) -> VfStatus {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => VfStatus::Panic,
    }
}

fn catch_ffi_void(f: impl FnOnce()) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
}

unsafe fn read_optional_utf8(ptr: *const c_char) -> Result<Option<String>, VfStatus> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| VfStatus::InvalidArg)?;
    Ok(Some(s.to_owned()))
}

unsafe fn write_cstring(out: *mut *mut c_char, value: String) -> VfStatus {
    if out.is_null() {
        return VfStatus::InvalidArg;
    }
    let sanitized = value.replace('\0', " ");
    let Ok(cstr) = CString::new(sanitized) else {
        return VfStatus::Internal;
    };
    unsafe {
        *out = cstr.into_raw();
    }
    VfStatus::Ok
}

unsafe extern "C" fn core_create(
    config: *const VfCoreConfig,
    out_core: *mut *mut VfCore,
) -> VfStatus {
    catch_ffi(|| {
        if out_core.is_null() {
            return VfStatus::InvalidArg;
        }
        let cfg = if config.is_null() {
            VfCoreConfig::default()
        } else {
            unsafe { *config }
        };
        let data_dir = match unsafe { read_optional_utf8(cfg.data_dir_utf8) } {
            Ok(Some(path)) if !path.trim().is_empty() => Some(PathBuf::from(path)),
            Ok(_) => None,
            Err(status) => return status,
        };
        let logger = HostLogger::new(cfg.log_callback, cfg.log_user_data);
        let core = CoreInner::new(data_dir, logger);
        // Perform initial runtime DLL conflict audit on creation so any
        // preloaded conflicting runtime DLL is logged immediately.
        let _ = core.check_runtime_dlls();
        let boxed = Box::new(core);
        unsafe {
            *out_core = Box::into_raw(boxed).cast::<VfCore>();
        }
        VfStatus::Ok
    })
}

unsafe extern "C" fn core_destroy(core: *mut VfCore) {
    catch_ffi_void(|| {
        if !core.is_null() {
            unsafe {
                drop(Box::from_raw(core.cast::<Arc<CoreInner>>()));
            }
        }
    });
}

unsafe extern "C" fn core_list_models_json(
    core: *mut VfCore,
    directory_utf8: *const c_char,
    out_json: *mut *mut c_char,
) -> VfStatus {
    catch_ffi(|| {
        if core.is_null() || out_json.is_null() {
            return VfStatus::InvalidArg;
        }
        let core = unsafe { &*core.cast::<Arc<CoreInner>>() };
        let directory = match unsafe { read_optional_utf8(directory_utf8) } {
            Ok(dir) => dir,
            Err(status) => return status,
        };
        match core.list_models_json(directory.as_deref()) {
            Ok(json) => unsafe { write_cstring(out_json, json) },
            Err(_) => VfStatus::ModelError,
        }
    })
}

unsafe extern "C" fn core_list_backends_json(
    core: *mut VfCore,
    out_json: *mut *mut c_char,
) -> VfStatus {
    catch_ffi(|| {
        if core.is_null() || out_json.is_null() {
            return VfStatus::InvalidArg;
        }
        let core = unsafe { &*core.cast::<Arc<CoreInner>>() };
        match core.list_backends_json() {
            Ok(json) => unsafe { write_cstring(out_json, json) },
            Err(_) => VfStatus::Internal,
        }
    })
}

unsafe extern "C" fn core_check_runtime_dlls_json(
    core: *mut VfCore,
    out_json: *mut *mut c_char,
) -> VfStatus {
    catch_ffi(|| {
        if core.is_null() || out_json.is_null() {
            return VfStatus::InvalidArg;
        }
        let core = unsafe { &*core.cast::<Arc<CoreInner>>() };
        let audit = core.check_runtime_dlls();
        match serde_json::to_string(&audit) {
            Ok(json) => unsafe { write_cstring(out_json, json) },
            Err(_) => VfStatus::Internal,
        }
    })
}

unsafe extern "C" fn string_free(ptr: *mut c_char) {
    catch_ffi_void(|| {
        if !ptr.is_null() {
            unsafe {
                drop(CString::from_raw(ptr));
            }
        }
    });
}

unsafe extern "C" fn session_create(
    core: *mut VfCore,
    out_session: *mut *mut VfSession,
) -> VfStatus {
    catch_ffi(|| {
        if core.is_null() || out_session.is_null() {
            return VfStatus::InvalidArg;
        }
        let core = unsafe { &*core.cast::<Arc<CoreInner>>() };
        match SessionInner::new(Arc::clone(core)) {
            Ok(session) => {
                unsafe {
                    *out_session = Box::into_raw(Box::new(session)).cast::<VfSession>();
                }
                VfStatus::Ok
            }
            Err(_) => VfStatus::SessionError,
        }
    })
}

unsafe extern "C" fn session_destroy(session: *mut VfSession) {
    catch_ffi_void(|| {
        if !session.is_null() {
            unsafe {
                drop(Box::from_raw(session.cast::<SessionInner>()));
            }
        }
    });
}

unsafe extern "C" fn session_configure_async(
    session: *mut VfSession,
    config_json_utf8: *const c_char,
) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() || config_json_utf8.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        let Ok(raw_json) = unsafe { CStr::from_ptr(config_json_utf8) }.to_str() else {
            return VfStatus::InvalidArg;
        };
        let Ok(config) = serde_json::from_str::<SessionConfigJson>(raw_json) else {
            return VfStatus::InvalidArg;
        };
        match session.configure_async(config) {
            Ok(()) => VfStatus::Ok,
            Err(_) => VfStatus::SessionError,
        }
    })
}

unsafe extern "C" fn session_set_controls(
    session: *mut VfSession,
    controls: *const VfConversionControls,
) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() || controls.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        let controls = unsafe { *controls };
        match session.set_controls(controls) {
            Ok(()) => VfStatus::Ok,
            Err(_) => VfStatus::InvalidArg,
        }
    })
}

/// ABI 1.2 optional entry point for control-thread live conversion and bypass
/// updates via JSON without breaking ABI 1.1 `VfCoreApi` / `VfConversionControls`.
/// Publishes atomically without restarting the session; must not be called from
/// a real-time audio callback.
///
/// # Safety
/// `session` must be a live `VfSession*` and `controls_json_utf8` a valid
/// NUL-terminated UTF-8 JSON object string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vf_core_session_set_controls_json(
    session: *mut VfSession,
    controls_json_utf8: *const c_char,
) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() || controls_json_utf8.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        let Ok(raw_json) = unsafe { CStr::from_ptr(controls_json_utf8) }.to_str() else {
            return VfStatus::InvalidArg;
        };
        let Ok(patch) = serde_json::from_str::<LiveControlsJson>(raw_json) else {
            return VfStatus::InvalidArg;
        };
        match session.set_controls_json(patch) {
            Ok(()) => VfStatus::Ok,
            Err(_) => VfStatus::InvalidArg,
        }
    })
}

/// ABI 1.2 optional entry point to unlock automatic pitch matching so the next
/// voiced speech frames recalibrate without resetting acoustic history or SOLA.
///
/// # Safety
/// `session` must be a live `VfSession*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vf_core_session_recalibrate_pitch(session: *mut VfSession) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        session.recalibrate_pitch();
        VfStatus::Ok
    })
}

unsafe extern "C" fn session_stop(session: *mut VfSession) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        match session.stop_async() {
            Ok(()) => VfStatus::Ok,
            Err(_) => VfStatus::SessionError,
        }
    })
}

unsafe extern "C" fn session_process_planar(
    session: *mut VfSession,
    planes: *const *mut f32,
    channels: u32,
    frames: u32,
    out_report: *mut VfProcessReport,
) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        match unsafe { session.process_planar(planes, channels, frames) } {
            Ok(report) => {
                if !out_report.is_null() {
                    unsafe {
                        out_report.write(report);
                    }
                }
                VfStatus::Ok
            }
            Err(status) => status,
        }
    })
}

unsafe extern "C" fn session_process_interleaved(
    session: *mut VfSession,
    samples: *mut f32,
    channels: u32,
    frames: u32,
    out_report: *mut VfProcessReport,
) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        match unsafe { session.process_interleaved(samples, channels, frames) } {
            Ok(report) => {
                if !out_report.is_null() {
                    unsafe {
                        out_report.write(report);
                    }
                }
                VfStatus::Ok
            }
            Err(status) => status,
        }
    })
}

unsafe extern "C" fn session_get_status(
    session: *mut VfSession,
    out_status: *mut VfSessionStatus,
) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() || out_status.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        unsafe {
            out_status.write(session.status());
        }
        VfStatus::Ok
    })
}

unsafe extern "C" fn session_get_status_json(
    session: *mut VfSession,
    out_json: *mut *mut c_char,
) -> VfStatus {
    catch_ffi(|| {
        if session.is_null() || out_json.is_null() {
            return VfStatus::InvalidArg;
        }
        let session = unsafe { &*session.cast::<SessionInner>() };
        match session.status_json() {
            Ok(json) => unsafe { write_cstring(out_json, json) },
            Err(_) => VfStatus::Internal,
        }
    })
}
