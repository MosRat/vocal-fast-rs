#![cfg(windows)]

//! Optional smoke test against a real locally installed OBS Studio `obs.dll`.
//! Automatically skips on CI machines where OBS Studio is not installed.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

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

fn find_real_obs_bin_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(explicit) = std::env::var("OBS_STUDIO_DIR") {
        candidates.push(PathBuf::from(explicit));
    }
    if let Ok(scoop) = std::env::var("SCOOP") {
        candidates.push(PathBuf::from(scoop).join("apps/obs-studio/current"));
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        candidates.push(PathBuf::from(profile).join("scoop/apps/obs-studio/current"));
    }
    candidates.push(PathBuf::from(r"D:\Scoop\apps\obs-studio\current"));
    candidates.push(PathBuf::from(r"C:\Program Files\obs-studio"));

    for root in candidates {
        let bin = root.join("bin").join("64bit");
        if bin.join("obs.dll").is_file() {
            return Some(bin);
        }
    }
    None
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
    assert!(status.success());
    find().expect("expected cdylib")
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetDllDirectoryW(path: *const u16) -> i32;
}

#[test]
fn real_obs_studio_loads_and_registers_vocal_fast_filter_if_installed() {
    let Some(obs_bin_dir) = find_real_obs_bin_dir() else {
        eprintln!("[real_obs_smoke] OBS Studio not found locally; skipping.");
        return;
    };
    let core_src = ensure_cdylib("vocal-ffi", "vocal_fast_core.dll");
    let plugin_src = ensure_cdylib("vocal-obs", "vocal_fast_obs.dll");

    let stage = TestDir::new("vocal-real-obs-smoke");
    let plugin_bin = stage.0.join("plugin").join("bin").join("64bit");
    let plugin_data = stage.0.join("plugin").join("data");
    let runtime_dir = stage.0.join("runtime");
    fs::create_dir_all(&plugin_bin).unwrap();
    fs::create_dir_all(plugin_data.join("locale")).unwrap();
    fs::create_dir_all(&runtime_dir).unwrap();

    let staged_plugin = plugin_bin.join("vocal-fast-obs.dll");
    fs::copy(&plugin_src, &staged_plugin).unwrap();
    fs::copy(&core_src, runtime_dir.join("vocal_fast_core.dll")).unwrap();
    fs::write(
        plugin_bin.join("runtime-pointer.json"),
        serde_json::json!({ "runtimeDir": runtime_dir.display().to_string() }).to_string(),
    )
    .unwrap();

    // Copy real locale and manifest files so OBS loads en-US strings too.
    let data_src = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("vocal-obs")
        .join("data");
    fs::copy(
        data_src.join("manifest.json"),
        plugin_data.join("manifest.json"),
    )
    .unwrap();
    fs::copy(
        data_src.join("locale").join("en-US.ini"),
        plugin_data.join("locale").join("en-US.ini"),
    )
    .unwrap();

    // Help obs.dll resolve its own sibling dependencies (w32-pthreads, avcodec, etc.).
    let wide_obs_bin: Vec<u16> = obs_bin_dir
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .chain(Some(0))
        .collect();
    unsafe { SetDllDirectoryW(wide_obs_bin.as_ptr()) };

    let obs_lib = unsafe { libloading::Library::new(obs_bin_dir.join("obs.dll")) }
        .expect("load real obs.dll");

    unsafe {
        let obs_startup: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void) -> bool,
        > = obs_lib.get(b"obs_startup\0").unwrap();
        let obs_shutdown: libloading::Symbol<'_, unsafe extern "C" fn()> =
            obs_lib.get(b"obs_shutdown\0").unwrap();
        let obs_open_module: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char) -> c_int,
        > = obs_lib.get(b"obs_open_module\0").unwrap();
        let obs_init_module: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void) -> bool> =
            obs_lib.get(b"obs_init_module\0").unwrap();
        let obs_source_get_display_name: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*const c_char) -> *const c_char,
        > = obs_lib.get(b"obs_source_get_display_name\0").unwrap();
        let obs_data_create: libloading::Symbol<'_, unsafe extern "C" fn() -> *mut c_void> =
            obs_lib.get(b"obs_data_create\0").unwrap();
        let obs_data_release: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            obs_lib.get(b"obs_data_release\0").unwrap();
        let obs_data_set_string: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char),
        > = obs_lib.get(b"obs_data_set_string\0").unwrap();
        let obs_source_create_private: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*const c_char, *const c_char, *mut c_void) -> *mut c_void,
        > = obs_lib.get(b"obs_source_create_private\0").unwrap();
        let obs_source_properties: libloading::Symbol<
            '_,
            unsafe extern "C" fn(*const c_void) -> *mut c_void,
        > = obs_lib.get(b"obs_source_properties\0").unwrap();
        let obs_properties_destroy: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            obs_lib.get(b"obs_properties_destroy\0").unwrap();
        let obs_source_release: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void)> =
            obs_lib.get(b"obs_source_release\0").unwrap();

        let cfg_dir = CString::new(stage.0.join("obs-cfg").display().to_string()).unwrap();
        assert!(obs_startup(
            c"en-US".as_ptr(),
            cfg_dir.as_ptr(),
            ptr::null_mut()
        ));

        let plugin_cstr = CString::new(staged_plugin.display().to_string()).unwrap();
        let data_cstr = CString::new(plugin_data.display().to_string()).unwrap();
        let mut module: *mut c_void = ptr::null_mut();
        let rc = obs_open_module(&mut module, plugin_cstr.as_ptr(), data_cstr.as_ptr());
        assert_eq!(rc, 0, "real obs_open_module must return MODULE_SUCCESS (0)");
        assert!(obs_init_module(module), "real obs_init_module must succeed");

        let display_name = obs_source_get_display_name(c"vocal_fast_voice_changer".as_ptr());
        assert!(!display_name.is_null());
        assert_eq!(
            CStr::from_ptr(display_name).to_str().unwrap(),
            "Vocal Fast Voice Changer"
        );

        let settings = obs_data_create();
        obs_data_set_string(settings, c"backend".as_ptr(), c"passthrough".as_ptr());
        let source = obs_source_create_private(
            c"vocal_fast_voice_changer".as_ptr(),
            c"SmokeFilter".as_ptr(),
            settings,
        );
        assert!(
            !source.is_null(),
            "real OBS must instantiate our audio filter"
        );

        let props = obs_source_properties(source);
        assert!(!props.is_null(), "real OBS must build filter properties UI");
        obs_properties_destroy(props);

        obs_source_release(source);
        obs_data_release(settings);
        obs_shutdown();
    }

    drop(obs_lib);
}
