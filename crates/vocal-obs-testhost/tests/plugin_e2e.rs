#![cfg(windows)]

use std::ffi::{CStr, c_char, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use obs::{ObsAudioData, ObsSourceInfo};

/// Serialize dynamic DLL tests within this process because Windows resolves
/// loaded modules by basename (`obs.dll`, `vocal-fast-obs.dll`).
static DLL_TEST_LOCK: Mutex<()> = Mutex::new(());

struct TestDir(PathBuf);

impl TestDir {
    fn new(prefix: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ensure_cdylib(package: &str, filename: &str) -> PathBuf {
    let find = || -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join(filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("debug")
            .join(filename);
        fallback.is_file().then_some(fallback)
    };
    if let Some(found) = find() {
        return found;
    }
    let status = std::process::Command::new(env!("CARGO"))
        .args(["build", "-p", package, "--lib"])
        .status()
        .expect("invoke cargo build");
    assert!(status.success(), "cargo build -p {package} --lib failed");
    find().unwrap_or_else(|| panic!("expected {filename} after cargo build -p {package}"))
}

fn copy_file(src: &Path, dst: &Path) {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::copy(src, dst).unwrap();
}

#[test]
fn obs_plugin_loads_external_core_and_streams_planar_audio_end_to_end() {
    let _guard = DLL_TEST_LOCK.lock().unwrap();
    let stub_obs_src = ensure_cdylib("vocal-obs-testhost", "obs.dll");
    let core_src = ensure_cdylib("vocal-ffi", "vocal_fast_core.dll");
    let plugin_src = ensure_cdylib("vocal-obs", "vocal_fast_obs.dll");

    let stage = TestDir::new("vocal-obs-e2e");
    let plugin_dir = stage.0.join("plugin");
    // Match production's external runtime pointer. Copying only the core DLL
    // strands its oneDNN, DirectML and TensorRT imports in the build directory.
    let runtime_dir = core_src.parent().expect("core DLL has a directory");
    let staged_obs = plugin_dir.join("obs.dll");
    let staged_plugin = plugin_dir.join("vocal-fast-obs.dll");
    copy_file(&stub_obs_src, &staged_obs);
    copy_file(&plugin_src, &staged_plugin);

    let pointer = serde_json::json!({
        "runtimeDir": runtime_dir.display().to_string(),
    });
    fs::write(
        plugin_dir.join("runtime-pointer.json"),
        serde_json::to_string_pretty(&pointer).unwrap(),
    )
    .unwrap();

    // Preload stub obs.dll so vocal-fast-obs.dll's `raw-dylib` imports bind to it.
    let obs_lib = unsafe { libloading::Library::new(&staged_obs) }.expect("load stub obs.dll");
    let plugin_lib =
        unsafe { libloading::Library::new(&staged_plugin) }.expect("load vocal-fast-obs.dll");

    unsafe {
        let reset: libloading::Symbol<'_, extern "C" fn(u32, usize)> =
            obs_lib.get(b"stub_obs_reset\0").unwrap();
        let get_registered: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut ObsSourceInfo, *mut usize) -> bool,
        > = obs_lib.get(b"stub_obs_get_registered\0").unwrap();
        let log_count: libloading::Symbol<'_, extern "C" fn() -> usize> =
            obs_lib.get(b"stub_obs_log_count\0").unwrap();
        let settings_create: libloading::Symbol<'_, extern "C" fn() -> *mut c_void> =
            obs_lib.get(b"stub_obs_settings_create\0").unwrap();
        let settings_destroy: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            obs_lib.get(b"stub_obs_settings_destroy\0").unwrap();
        let settings_set_string: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char),
        > = obs_lib.get(b"stub_obs_settings_set_string\0").unwrap();
        let settings_set_bool: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char, bool),
        > = obs_lib.get(b"stub_obs_settings_set_bool\0").unwrap();
        let settings_set_double: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char, f64),
        > = obs_lib.get(b"stub_obs_settings_set_double\0").unwrap();
        let settings_get_double: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char) -> f64,
        > = obs_lib.get(b"stub_obs_settings_get_double\0").unwrap();
        let properties_count: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void) -> usize> =
            obs_lib.get(b"stub_obs_properties_count\0").unwrap();
        let prop_desc: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char) -> *const c_char,
        > = obs_lib.get(b"stub_obs_property_description\0").unwrap();
        let trigger_button: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char) -> bool,
        > = obs_lib.get(b"stub_obs_trigger_button\0").unwrap();
        let trigger_modified: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void) -> bool,
        > = obs_lib.get(b"stub_obs_trigger_modified\0").unwrap();
        let source_updates: libloading::Symbol<'_, extern "C" fn() -> usize> =
            obs_lib.get(b"stub_obs_source_update_count\0").unwrap();
        let properties_destroy: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            obs_lib.get(b"stub_obs_properties_destroy\0").unwrap();

        reset(48_000, 2);

        let mod_set_ptr: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            plugin_lib.get(b"obs_module_set_pointer\0").unwrap();
        let mod_ver: libloading::Symbol<'_, extern "C" fn() -> u32> =
            plugin_lib.get(b"obs_module_ver\0").unwrap();
        let mod_load: libloading::Symbol<'_, unsafe extern "C" fn() -> bool> =
            plugin_lib.get(b"obs_module_load\0").unwrap();
        let mod_unload: libloading::Symbol<'_, unsafe extern "C" fn()> =
            plugin_lib.get(b"obs_module_unload\0").unwrap();

        let dummy_module = 0x1234usize as *mut c_void;
        mod_set_ptr(dummy_module);
        assert_eq!(mod_ver(), 30u32 << 24);
        assert!(mod_load(), "obs_module_load must return true");

        let mut info = std::mem::MaybeUninit::<ObsSourceInfo>::zeroed();
        let mut reg_size = 0usize;
        assert!(get_registered(info.as_mut_ptr(), &mut reg_size));
        let info = info.assume_init();
        assert_eq!(reg_size, 408);
        assert_eq!(
            CStr::from_ptr(info.id).to_str().unwrap(),
            "vocal_fast_voice_changer"
        );
        let name = (info.get_name.unwrap())(ptr::null_mut());
        assert_eq!(
            CStr::from_ptr(name).to_str().unwrap(),
            "Vocal Fast Voice Changer"
        );

        let settings = settings_create();
        (info.get_defaults.unwrap())(settings);
        assert!(
            (settings_get_double(settings, c"rms_mix_rate".as_ptr()) - 0.30).abs() < 1e-6,
            "OBS new filter default rms_mix_rate should be 0.30"
        );
        assert!(
            (settings_get_double(settings, c"response_threshold_db".as_ptr()) - (-60.0)).abs()
                < 1e-6,
            "OBS new filter default response_threshold_db should be -60.0 (disabled)"
        );
        settings_set_string(settings, c"backend".as_ptr(), c"passthrough".as_ptr());

        let dummy_source = 0x5678usize as *mut c_void;
        let filter = (info.create.unwrap())(settings, dummy_source);
        assert!(!filter.is_null());

        // Inspect OBS properties UI creation (including refresh button, compute margin, silence gate, and recalibrate button).
        let props = (info.get_properties.unwrap())(filter);
        assert!(properties_count(props) >= 16);
        let gate_label = CStr::from_ptr(prop_desc(props, c"response_threshold_db".as_ptr()))
            .to_str()
            .unwrap();
        assert!(gate_label.contains("Silence Gate"));
        assert!(trigger_button(props, c"recalibrate_pitch".as_ptr()));
        settings_set_double(settings, c"response_threshold_db".as_ptr(), -40.0);
        (info.update.unwrap())(filter, settings);
        settings_set_double(settings, c"response_threshold_db".as_ptr(), -60.0);
        (info.update.unwrap())(filter, settings);
        assert!(trigger_modified(
            props,
            c"auto_pitch_enabled".as_ptr(),
            settings
        ));
        let pitch_label = CStr::from_ptr(prop_desc(props, c"pitch_semitones".as_ptr()))
            .to_str()
            .unwrap();
        assert!(pitch_label.contains("Additional Pitch Shift"));
        settings_set_bool(settings, c"auto_pitch_enabled".as_ptr(), false);
        assert!(trigger_modified(
            props,
            c"auto_pitch_enabled".as_ptr(),
            settings
        ));
        let direct_label = CStr::from_ptr(prop_desc(props, c"pitch_semitones".as_ptr()))
            .to_str()
            .unwrap();
        assert_eq!(direct_label, "Pitch Shift (semitones)");
        settings_set_bool(settings, c"auto_pitch_enabled".as_ptr(), true);
        properties_destroy(props);

        // Pump variable-size planar stereo frames until async coordinator brings
        // the passthrough session online and delivers processed output.
        let mut left = vec![0.0_f32; 1024];
        let mut right = vec![0.0_f32; 1024];
        let mut received_steady = false;
        let mut base_ts = 1_000_000_000_u64;

        for step in 0..100 {
            let frames = if step % 2 == 0 { 480usize } else { 1024usize };
            left[..frames].fill(0.5);
            right[..frames].fill(0.5);
            let mut audio = ObsAudioData {
                data: [ptr::null_mut(); 8],
                frames: frames as u32,
                timestamp: base_ts,
            };
            audio.data[0] = left.as_mut_ptr().cast::<u8>();
            audio.data[1] = right.as_mut_ptr().cast::<u8>();

            let out = (info.filter_audio.unwrap())(filter, &mut audio);
            assert_eq!(out, &mut audio as *mut ObsAudioData);
            // Default behavior: timestamp MUST remain unchanged (0 ms extra OBS buffering).
            assert_eq!(audio.timestamp, base_ts);

            if step > 10 && left[..frames].iter().all(|s| (*s - 0.5).abs() < 0.02) {
                received_steady = true;
                break;
            }
            base_ts += (frames as u64 * 1_000_000_000) / 48_000;
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            received_steady,
            "expected vocal-fast-obs.dll to stream steady audio through vocal_fast_core.dll"
        );

        // Status banner refreshes via button click and reports underflow telemetry,
        // and the async load watcher notifies OBS once loading finishes.
        let props_running = (info.get_properties.unwrap())(filter);
        assert!(trigger_button(props_running, c"refresh_status".as_ptr()));
        let status_desc = CStr::from_ptr(prop_desc(props_running, c"status_info".as_ptr()))
            .to_str()
            .unwrap();
        assert!(
            status_desc.contains("Running") && status_desc.contains("Underflow"),
            "expected Running status with underflow telemetry, got: {status_desc}"
        );
        properties_destroy(props_running);
        for _ in 0..40 {
            if source_updates() >= 1 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            source_updates() >= 1,
            "expected status watcher to notify OBS when async load completed"
        );

        // Opt-in timestamp compensation shifts timestamp backward by nominal latency.
        settings_set_bool(settings, c"compensate_timestamp".as_ptr(), true);
        (info.update.unwrap())(filter, settings);
        left[..480].fill(0.5);
        right[..480].fill(0.5);
        let original_ts = 5_000_000_000_u64;
        let mut audio = ObsAudioData {
            data: [ptr::null_mut(); 8],
            frames: 480,
            timestamp: original_ts,
        };
        audio.data[0] = left.as_mut_ptr().cast::<u8>();
        audio.data[1] = right.as_mut_ptr().cast::<u8>();
        (info.filter_audio.unwrap())(filter, &mut audio);
        assert!(
            audio.timestamp < original_ts,
            "expected opt-in compensate_timestamp to shift audio.timestamp backward (got {} vs {})",
            audio.timestamp,
            original_ts
        );

        (info.destroy.unwrap())(filter);

        // Regression test: if an OBS properties dialog outlives `filter_destroy`,
        // invoking its callbacks afterwards must not dereference freed memory.
        let props_stale = (info.get_properties.unwrap())(ptr::null_mut());
        assert!(trigger_button(props_stale, c"refresh_status".as_ptr()));
        properties_destroy(props_stale);

        // Also test creating a second filter, opening properties, destroying
        // the filter FIRST, then firing both button and modified callbacks on
        // the still-open properties handle.
        let filter2 = (info.create.unwrap())(settings, dummy_source);
        assert!(!filter2.is_null());
        let props_outliving = (info.get_properties.unwrap())(filter2);
        (info.destroy.unwrap())(filter2);
        assert!(trigger_button(props_outliving, c"refresh_status".as_ptr()));
        assert!(trigger_button(
            props_outliving,
            c"recalibrate_pitch".as_ptr()
        ));
        assert!(trigger_modified(
            props_outliving,
            c"auto_pitch_enabled".as_ptr(),
            settings
        ));
        let closed_desc = CStr::from_ptr(prop_desc(props_outliving, c"status_info".as_ptr()))
            .to_str()
            .unwrap();
        assert_eq!(closed_desc, "Session closed.");
        properties_destroy(props_outliving);

        settings_destroy(settings);
        mod_unload();

        assert!(log_count() > 0, "expected OBS blog() messages from plugin");
    }

    drop(plugin_lib);
    drop(obs_lib);
}

#[test]
fn obs_plugin_stays_safe_and_passes_through_when_core_dll_is_missing() {
    let _guard = DLL_TEST_LOCK.lock().unwrap();
    let stub_obs_src = ensure_cdylib("vocal-obs-testhost", "obs.dll");
    let plugin_src = ensure_cdylib("vocal-obs", "vocal_fast_obs.dll");

    let stage = TestDir::new("vocal-obs-missing-core");
    let plugin_dir = stage.0.join("plugin");
    let staged_obs = plugin_dir.join("obs.dll");
    let staged_plugin = plugin_dir.join("vocal-fast-obs.dll");
    copy_file(&stub_obs_src, &staged_obs);
    copy_file(&plugin_src, &staged_plugin);

    // Intentionally omit runtime-pointer.json and vocal_fast_core.dll.
    let obs_lib = unsafe { libloading::Library::new(&staged_obs) }.expect("load stub obs.dll");
    let plugin_lib =
        unsafe { libloading::Library::new(&staged_plugin) }.expect("load vocal-fast-obs.dll");

    unsafe {
        let reset: libloading::Symbol<'_, extern "C" fn(u32, usize)> =
            obs_lib.get(b"stub_obs_reset\0").unwrap();
        let get_registered: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut ObsSourceInfo, *mut usize) -> bool,
        > = obs_lib.get(b"stub_obs_get_registered\0").unwrap();
        let settings_create: libloading::Symbol<'_, extern "C" fn() -> *mut c_void> =
            obs_lib.get(b"stub_obs_settings_create\0").unwrap();
        let settings_destroy: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            obs_lib.get(b"stub_obs_settings_destroy\0").unwrap();
        let properties_destroy: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            obs_lib.get(b"stub_obs_properties_destroy\0").unwrap();

        reset(48_000, 2);

        let mod_load: libloading::Symbol<'_, unsafe extern "C" fn() -> bool> =
            plugin_lib.get(b"obs_module_load\0").unwrap();
        let mod_unload: libloading::Symbol<'_, unsafe extern "C" fn()> =
            plugin_lib.get(b"obs_module_unload\0").unwrap();

        // Must still register cleanly so OBS users see the diagnostic banner instead of a crash.
        assert!(mod_load());
        let mut info = std::mem::MaybeUninit::<ObsSourceInfo>::zeroed();
        assert!(get_registered(info.as_mut_ptr(), ptr::null_mut()));
        let info = info.assume_init();

        let settings = settings_create();
        let filter = (info.create.unwrap())(settings, ptr::null_mut());
        assert!(!filter.is_null());

        let props = (info.get_properties.unwrap())(filter);
        properties_destroy(props);

        let mut left = vec![0.33_f32; 480];
        let mut right = vec![-0.33_f32; 480];
        let mut audio = ObsAudioData {
            data: [ptr::null_mut(); 8],
            frames: 480,
            timestamp: 999,
        };
        audio.data[0] = left.as_mut_ptr().cast::<u8>();
        audio.data[1] = right.as_mut_ptr().cast::<u8>();
        (info.filter_audio.unwrap())(filter, &mut audio);
        assert!(left.iter().all(|s| *s == 0.33));
        assert!(right.iter().all(|s| *s == -0.33));
        assert_eq!(audio.timestamp, 999);

        (info.destroy.unwrap())(filter);
        settings_destroy(settings);
        mod_unload();
    }

    drop(plugin_lib);
    drop(obs_lib);
}
