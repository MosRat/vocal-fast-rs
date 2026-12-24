//! Mirror of `crates/vocal-ffi/include/vocal_fast_core.h` for dynamic loading
//! without linking `vocal-ffi` or any heavy backend dependencies into the OBS
//! shim.

use std::ffi::{c_char, c_void};

pub const VF_CORE_ABI_MAJOR: u32 = 1;

#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub enum VfStatus {
    Ok = 0,
    InvalidArg = 1,
    AbiMismatch = 2,
    NotReady = 3,
    Busy = 4,
    BackendUnavailable = 5,
    ModelError = 6,
    SessionError = 7,
    Panic = 8,
    Internal = 9,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub enum VfSessionState {
    Idle = 0,
    Loading = 1,
    Running = 2,
    Bypassed = 3,
    Error = 4,
}

pub type VfLogCallback =
    Option<unsafe extern "C" fn(level: i32, message: *const c_char, user_data: *mut c_void)>;

#[repr(C)]
pub struct VfCore {
    _private: [u8; 0],
}

#[repr(C)]
pub struct VfSession {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VfCoreConfig {
    pub data_dir_utf8: *const c_char,
    pub log_callback: VfLogCallback,
    pub log_user_data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VfConversionControls {
    pub pitch_semitones: f32,
    pub auto_pitch_enabled: u8,
    pub _pad0: [u8; 3],
    pub auto_pitch_target_hz: f32,
    pub index_ratio: f32,
    pub protect: f32,
    pub rms_mix_rate: f32,
    pub bypass: u8,
    pub _pad1: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VfProcessReport {
    pub frames_processed: u32,
    pub underflow_samples: u32,
    pub input_overflows: u32,
    pub passthrough: u8,
    pub priming: u8,
    /// Active port latency in 100 microsecond units (formerly reserved).
    pub latency_100us: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VfSessionStatus {
    pub state: i32,
    pub nominal_latency_frames: u32,
    pub nominal_latency_ms: f64,
    pub processing_ms: f64,
    pub processing_load_percent: f64,
    pub underflow_ms_per_second: f64,
    pub has_error: u8,
    pub dll_conflict_detected: u8,
    pub _pad: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VfCoreApi {
    pub abi_major: u32,
    pub abi_minor: u32,
    pub struct_size: u32,
    pub _reserved: u32,

    pub core_create:
        unsafe extern "C" fn(config: *const VfCoreConfig, out_core: *mut *mut VfCore) -> VfStatus,
    pub core_destroy: unsafe extern "C" fn(core: *mut VfCore),
    pub core_list_models_json: unsafe extern "C" fn(
        core: *mut VfCore,
        directory_utf8: *const c_char,
        out_json: *mut *mut c_char,
    ) -> VfStatus,
    pub core_list_backends_json:
        unsafe extern "C" fn(core: *mut VfCore, out_json: *mut *mut c_char) -> VfStatus,
    pub core_check_runtime_dlls_json:
        unsafe extern "C" fn(core: *mut VfCore, out_json: *mut *mut c_char) -> VfStatus,
    pub string_free: unsafe extern "C" fn(ptr: *mut c_char),

    pub session_create:
        unsafe extern "C" fn(core: *mut VfCore, out_session: *mut *mut VfSession) -> VfStatus,
    pub session_destroy: unsafe extern "C" fn(session: *mut VfSession),
    pub session_configure_async:
        unsafe extern "C" fn(session: *mut VfSession, config_json_utf8: *const c_char) -> VfStatus,
    pub session_set_controls: unsafe extern "C" fn(
        session: *mut VfSession,
        controls: *const VfConversionControls,
    ) -> VfStatus,
    pub session_stop: unsafe extern "C" fn(session: *mut VfSession) -> VfStatus,
    pub session_process_planar: unsafe extern "C" fn(
        session: *mut VfSession,
        planes: *const *mut f32,
        channels: u32,
        frames: u32,
        out_report: *mut VfProcessReport,
    ) -> VfStatus,
    pub session_process_interleaved: unsafe extern "C" fn(
        session: *mut VfSession,
        samples: *mut f32,
        channels: u32,
        frames: u32,
        out_report: *mut VfProcessReport,
    ) -> VfStatus,
    pub session_get_status:
        unsafe extern "C" fn(session: *mut VfSession, out_status: *mut VfSessionStatus) -> VfStatus,
    pub session_get_status_json:
        unsafe extern "C" fn(session: *mut VfSession, out_json: *mut *mut c_char) -> VfStatus,
}

pub type VfCoreGetApiFn = unsafe extern "C" fn(abi_major: u32, out_api: *mut VfCoreApi) -> VfStatus;

/// Optional ABI 1.2 symbol for control-thread JSON live conversion updates.
pub type VfSessionSetControlsJsonFn =
    unsafe extern "C" fn(session: *mut VfSession, controls_json_utf8: *const c_char) -> VfStatus;

/// Optional ABI 1.2 symbol to unlock automatic pitch matching for recalibration.
pub type VfSessionRecalibratePitchFn = unsafe extern "C" fn(session: *mut VfSession) -> VfStatus;
