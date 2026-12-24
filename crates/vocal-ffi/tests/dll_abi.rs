use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use vocal_fast_core::abi::{
    VF_CORE_ABI_MAJOR, VfConversionControls, VfCore, VfCoreApi, VfCoreConfig, VfProcessReport,
    VfSession, VfSessionState, VfSessionStatus, VfStatus,
};

type GetApiFn = unsafe extern "C" fn(u32, *mut VfCoreApi) -> VfStatus;
type SetControlsJsonFn = unsafe extern "C" fn(*mut VfSession, *const c_char) -> VfStatus;
type RecalibratePitchFn = unsafe extern "C" fn(*mut VfSession) -> VfStatus;

fn locate_core_dll() -> PathBuf {
    #[cfg(windows)]
    let filename = "vocal_fast_core.dll";
    #[cfg(target_os = "macos")]
    let filename = "libvocal_fast_core.dylib";
    #[cfg(all(unix, not(target_os = "macos")))]
    let filename = "libvocal_fast_core.so";

    let find = || -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join(filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        let workspace_fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("debug")
            .join(filename);
        workspace_fallback.is_file().then_some(workspace_fallback)
    };

    if let Some(found) = find() {
        return found;
    }

    // `cargo test --workspace` compiles the rlib target without always emitting
    // the cdylib artifact first; build the cdylib on demand for this ABI test.
    let status = std::process::Command::new(env!("CARGO"))
        .args(["build", "-p", "vocal-ffi", "--lib"])
        .status()
        .expect("invoke cargo build for vocal-ffi cdylib");
    assert!(status.success(), "cargo build -p vocal-ffi --lib failed");

    find().unwrap_or_else(|| panic!("expected compiled cdylib '{filename}' after cargo build"))
}

unsafe extern "C" fn collect_log(level: i32, message: *const c_char, user_data: *mut c_void) {
    if message.is_null() || user_data.is_null() {
        return;
    }
    let logs = unsafe { &*(user_data as *const Mutex<Vec<(i32, String)>>) };
    if let Ok(text) = unsafe { CStr::from_ptr(message) }.to_str()
        && let Ok(mut guard) = logs.lock()
    {
        guard.push((level, text.to_owned()));
    }
}

fn wait_for_state(
    api: &VfCoreApi,
    session: *mut VfSession,
    expected: VfSessionState,
    timeout: Duration,
) -> VfSessionStatus {
    let deadline = Instant::now() + timeout;
    let mut status = VfSessionStatus::default();
    while Instant::now() < deadline {
        let rc = unsafe { (api.session_get_status)(session, &mut status) };
        assert_eq!(rc, VfStatus::Ok);
        if status.state == expected as i32 {
            return status;
        }
        thread::sleep(Duration::from_millis(5));
    }
    status
}

#[test]
fn dynamic_dll_abi_round_trip_multi_session_and_error_guards() {
    let dll_path = locate_core_dll();
    let library = unsafe { libloading::Library::new(&dll_path) }.expect("load vocal_fast_core");
    let get_api: libloading::Symbol<'_, GetApiFn> =
        unsafe { library.get(b"vf_core_get_api\0") }.expect("resolve vf_core_get_api");

    let mut api = std::mem::MaybeUninit::<VfCoreApi>::zeroed();
    assert_eq!(
        unsafe { get_api(VF_CORE_ABI_MAJOR + 99, api.as_mut_ptr()) },
        VfStatus::AbiMismatch
    );
    assert_eq!(
        unsafe { get_api(VF_CORE_ABI_MAJOR, std::ptr::null_mut()) },
        VfStatus::InvalidArg
    );
    assert_eq!(
        unsafe { get_api(VF_CORE_ABI_MAJOR, api.as_mut_ptr()) },
        VfStatus::Ok
    );
    let api = unsafe { api.assume_init() };
    assert_eq!(api.abi_major, VF_CORE_ABI_MAJOR);
    assert_eq!(api.struct_size, std::mem::size_of::<VfCoreApi>() as u32);

    let logs = Box::new(Mutex::new(Vec::<(i32, String)>::new()));
    let logs_ptr = (&*logs as *const Mutex<Vec<(i32, String)>>) as *mut c_void;
    let core_cfg = VfCoreConfig {
        data_dir_utf8: std::ptr::null(),
        log_callback: Some(collect_log),
        log_user_data: logs_ptr,
    };
    let mut core: *mut VfCore = std::ptr::null_mut();
    assert_eq!(
        unsafe { (api.core_create)(&core_cfg, &mut core) },
        VfStatus::Ok
    );
    assert!(!core.is_null());

    // Query backends JSON and DLL audit JSON through the C ABI.
    let mut json_ptr: *mut c_char = std::ptr::null_mut();
    assert_eq!(
        unsafe { (api.core_list_backends_json)(core, &mut json_ptr) },
        VfStatus::Ok
    );
    let backends_json = unsafe { CStr::from_ptr(json_ptr) }
        .to_str()
        .expect("utf8")
        .to_owned();
    unsafe { (api.string_free)(json_ptr) };
    let parsed_backends: serde_json::Value = serde_json::from_str(&backends_json).unwrap();
    assert!(parsed_backends["backends"].is_array());

    json_ptr = std::ptr::null_mut();
    assert_eq!(
        unsafe { (api.core_check_runtime_dlls_json)(core, &mut json_ptr) },
        VfStatus::Ok
    );
    let dll_json = unsafe { CStr::from_ptr(json_ptr) }
        .to_str()
        .expect("utf8")
        .to_owned();
    unsafe { (api.string_free)(json_ptr) };
    let parsed_dlls: serde_json::Value = serde_json::from_str(&dll_json).unwrap();
    assert!(parsed_dlls["modules"].is_array());

    // Create two independent sessions (simulating two OBS filters).
    let mut session_a: *mut VfSession = std::ptr::null_mut();
    let mut session_b: *mut VfSession = std::ptr::null_mut();
    assert_eq!(
        unsafe { (api.session_create)(core, &mut session_a) },
        VfStatus::Ok
    );
    assert_eq!(
        unsafe { (api.session_create)(core, &mut session_b) },
        VfStatus::Ok
    );

    // Unconfigured session passes planar audio through untouched.
    let mut ch0 = vec![0.42_f32; 1024];
    let mut ch1 = vec![-0.42_f32; 1024];
    let ptrs = [ch0.as_mut_ptr(), ch1.as_mut_ptr()];
    assert_eq!(std::mem::size_of::<VfProcessReport>(), 16);
    assert_eq!(std::mem::offset_of!(VfProcessReport, latency_100us), 14);
    let mut report = VfProcessReport::default();
    assert_eq!(
        unsafe { (api.session_process_planar)(session_a, ptrs.as_ptr(), 2, 1024, &mut report) },
        VfStatus::Ok
    );
    assert_eq!(report.passthrough, 1);
    assert!(ch0.iter().all(|s| *s == 0.42));

    // Guard against invalid args without crashing.
    assert_eq!(
        unsafe { (api.session_process_planar)(session_a, std::ptr::null(), 2, 480, &mut report) },
        VfStatus::InvalidArg
    );
    assert_eq!(
        unsafe { (api.session_process_planar)(session_a, ptrs.as_ptr(), 99, 480, &mut report) },
        VfStatus::InvalidArg
    );

    // Configure session_a asynchronously with passthrough backend (48 kHz stereo).
    let cfg_json = CString::new(
        r#"{"backend":"passthrough","sampleRate":48000,"channels":2,"computeMarginMs":10}"#,
    )
    .unwrap();
    assert_eq!(
        unsafe { (api.session_configure_async)(session_a, cfg_json.as_ptr()) },
        VfStatus::Ok
    );
    let running_status = wait_for_state(
        &api,
        session_a,
        VfSessionState::Running,
        Duration::from_secs(5),
    );
    assert_eq!(running_status.state, VfSessionState::Running as i32);
    assert!(running_status.nominal_latency_ms > 0.0);

    // Stream variable-size OBS-like planar frames and confirm processed output arrives.
    let mut received = false;
    for step in 0..80 {
        let frames = match step % 3 {
            0 => 480_usize,
            1 => 1024,
            _ => 960,
        };
        ch0[..frames].fill(0.5);
        ch1[..frames].fill(0.5);
        let rc = unsafe {
            (api.session_process_planar)(session_a, ptrs.as_ptr(), 2, frames as u32, &mut report)
        };
        assert_eq!(rc, VfStatus::Ok);
        assert_eq!(report.passthrough, 0);
        assert_eq!(
            report.latency_100us,
            (running_status.nominal_latency_ms * 10.0).round() as u16
        );
        if report.priming == 0 && ch0[..frames].iter().all(|s| (*s - 0.5).abs() < 0.02) {
            received = true;
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        received,
        "expected processed planar audio from vocal_fast_core.dll"
    );

    // Live bypass control toggles state to Bypassed and leaves audio untouched.
    let controls = VfConversionControls {
        pitch_semitones: 2.0,
        bypass: 1,
        ..VfConversionControls::default()
    };
    assert_eq!(
        unsafe { (api.session_set_controls)(session_a, &controls) },
        VfStatus::Ok
    );
    let mut bypass_status = VfSessionStatus::default();
    assert_eq!(
        unsafe { (api.session_get_status)(session_a, &mut bypass_status) },
        VfStatus::Ok
    );
    assert_eq!(bypass_status.state, VfSessionState::Bypassed as i32);

    ch0[..480].fill(0.75);
    ch1[..480].fill(0.75);
    assert_eq!(
        unsafe { (api.session_process_planar)(session_a, ptrs.as_ptr(), 2, 480, &mut report) },
        VfStatus::Ok
    );
    assert_eq!(report.passthrough, 1);
    assert!(ch0[..480].iter().all(|s| *s == 0.75));

    // Invalid NaN control is rejected without crashing or corrupting state.
    let bad_controls = VfConversionControls {
        pitch_semitones: f32::NAN,
        ..VfConversionControls::default()
    };
    assert_eq!(
        unsafe { (api.session_set_controls)(session_a, &bad_controls) },
        VfStatus::InvalidArg
    );

    // ABI 1.2 JSON live controls update `responseThresholdDb` without restarting.
    let set_controls_json: libloading::Symbol<'_, SetControlsJsonFn> =
        unsafe { library.get(b"vf_core_session_set_controls_json\0") }
            .expect("resolve vf_core_session_set_controls_json");
    let gate_json = CString::new(r#"{"responseThresholdDb":-42.0,"rmsMixRate":0.3}"#).unwrap();
    assert_eq!(
        unsafe { set_controls_json(session_a, gate_json.as_ptr()) },
        VfStatus::Ok
    );
    let bad_gate_json = CString::new(r#"{"responseThresholdDb":-99.0}"#).unwrap();
    assert_eq!(
        unsafe { set_controls_json(session_a, bad_gate_json.as_ptr()) },
        VfStatus::InvalidArg
    );
    let recalibrate_pitch: libloading::Symbol<'_, RecalibratePitchFn> =
        unsafe { library.get(b"vf_core_session_recalibrate_pitch\0") }
            .expect("resolve vf_core_session_recalibrate_pitch");
    assert_eq!(
        unsafe { recalibrate_pitch(std::ptr::null_mut()) },
        VfStatus::InvalidArg
    );
    assert_eq!(unsafe { recalibrate_pitch(session_a) }, VfStatus::Ok);

    // Rich JSON status snapshot works and frees cleanly.
    json_ptr = std::ptr::null_mut();
    assert_eq!(
        unsafe { (api.session_get_status_json)(session_a, &mut json_ptr) },
        VfStatus::Ok
    );
    let status_json = unsafe { CStr::from_ptr(json_ptr) }
        .to_str()
        .expect("utf8")
        .to_owned();
    unsafe { (api.string_free)(json_ptr) };
    let parsed_status: serde_json::Value = serde_json::from_str(&status_json).unwrap();
    assert_eq!(parsed_status["state"], "bypassed");

    // Stop session_a -> Idle.
    assert_eq!(unsafe { (api.session_stop)(session_a) }, VfStatus::Ok);
    let stopped = wait_for_state(
        &api,
        session_a,
        VfSessionState::Idle,
        Duration::from_secs(5),
    );
    assert_eq!(stopped.state, VfSessionState::Idle as i32);

    // Clean teardown of both sessions and core.
    unsafe {
        (api.session_destroy)(session_b);
        (api.session_destroy)(session_a);
        (api.core_destroy)(core);
    }

    assert!(
        !logs.lock().unwrap().is_empty(),
        "expected scoped host logger to capture core session lifecycle logs"
    );
}
