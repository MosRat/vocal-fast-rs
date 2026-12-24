//! Minimal OBS Studio 30.0.0 C ABI bindings using `raw-dylib` (zero OBS SDK
//! or `obs.lib` required at build time).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

pub const MAX_AV_PLANES: usize = 8;
pub const OBS_SOURCE_TYPE_FILTER: u32 = 1;
pub const OBS_SOURCE_AUDIO: u32 = 1 << 1;

// OBS 30.0.0 semantic version: MAKE_SEMANTIC_VERSION(30, 0, 0)
pub const LIBOBS_API_VER_30_0_0: u32 = 30u32 << 24;

pub const LOG_ERROR: c_int = 100;
pub const LOG_WARNING: c_int = 200;
pub const LOG_INFO: c_int = 300;
pub const LOG_DEBUG: c_int = 400;

pub const OBS_COMBO_TYPE_LIST: c_int = 2;
pub const OBS_COMBO_FORMAT_STRING: c_int = 3;
pub const OBS_PATH_FILE: c_int = 0;
pub const OBS_TEXT_INFO: c_int = 3;

pub type ObsPropertyModified2 = Option<
    unsafe extern "C" fn(
        priv_data: *mut c_void,
        props: *mut c_void,
        property: *mut c_void,
        settings: *mut c_void,
    ) -> bool,
>;

pub type ObsPropertyClicked = Option<
    unsafe extern "C" fn(props: *mut c_void, property: *mut c_void, data: *mut c_void) -> bool,
>;

#[repr(C)]
pub struct ObsAudioData {
    pub data: [*mut u8; MAX_AV_PLANES],
    pub frames: u32,
    pub timestamp: u64,
}

#[repr(C)]
pub struct ObsSourceInfo {
    pub id: *const c_char,
    pub type_: u32,
    pub output_flags: u32,
    pub get_name: Option<unsafe extern "C" fn(*mut c_void) -> *const c_char>,
    pub create: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void>,
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    pub get_width: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub get_height: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub get_defaults: Option<unsafe extern "C" fn(*mut c_void)>,
    pub get_properties: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    pub update: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub activate: Option<unsafe extern "C" fn(*mut c_void)>,
    pub deactivate: Option<unsafe extern "C" fn(*mut c_void)>,
    pub show: Option<unsafe extern "C" fn(*mut c_void)>,
    pub hide: Option<unsafe extern "C" fn(*mut c_void)>,
    pub video_tick: Option<unsafe extern "C" fn(*mut c_void, f32)>,
    pub video_render: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub filter_video: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void>,
    pub filter_audio:
        Option<unsafe extern "C" fn(*mut c_void, *mut ObsAudioData) -> *mut ObsAudioData>,
    pub enum_active_sources: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void)>,
    pub save: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub load: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub mouse_click: Option<unsafe extern "C" fn(*mut c_void, *const c_void, i32, bool, u32)>,
    pub mouse_move: Option<unsafe extern "C" fn(*mut c_void, *const c_void, bool)>,
    pub mouse_wheel: Option<unsafe extern "C" fn(*mut c_void, *const c_void, c_int, c_int)>,
    pub focus: Option<unsafe extern "C" fn(*mut c_void, bool)>,
    pub key_click: Option<unsafe extern "C" fn(*mut c_void, *const c_void, bool)>,
    pub filter_remove: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub type_data: *mut c_void,
    pub free_type_data: Option<unsafe extern "C" fn(*mut c_void)>,
    pub audio_render:
        Option<unsafe extern "C" fn(*mut c_void, *mut u64, *mut c_void, u32, usize, usize) -> bool>,
    pub enum_all_sources: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void)>,
    pub transition_start: Option<unsafe extern "C" fn(*mut c_void)>,
    pub transition_stop: Option<unsafe extern "C" fn(*mut c_void)>,
    pub get_defaults2: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub get_properties2: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void>,
    pub audio_mix:
        Option<unsafe extern "C" fn(*mut c_void, *mut u64, *mut c_void, usize, usize) -> bool>,
    pub icon_type: u32,
    pub media_play_pause: Option<unsafe extern "C" fn(*mut c_void, bool)>,
    pub media_restart: Option<unsafe extern "C" fn(*mut c_void)>,
    pub media_stop: Option<unsafe extern "C" fn(*mut c_void)>,
    pub media_next: Option<unsafe extern "C" fn(*mut c_void)>,
    pub media_previous: Option<unsafe extern "C" fn(*mut c_void)>,
    pub media_get_duration: Option<unsafe extern "C" fn(*mut c_void) -> i64>,
    pub media_get_time: Option<unsafe extern "C" fn(*mut c_void) -> i64>,
    pub media_set_time: Option<unsafe extern "C" fn(*mut c_void, i64)>,
    pub media_get_state: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub version: u32,
    pub unversioned_id: *const c_char,
    pub missing_files: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
    pub video_get_color_space: Option<unsafe extern "C" fn(*mut c_void, usize, *const u32) -> u32>,
    pub filter_add: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
}

#[link(name = "obs", kind = "raw-dylib")]
unsafe extern "C" {
    pub fn obs_register_source_s(info: *const ObsSourceInfo, size: usize);
    pub fn obs_get_version() -> u32;
    pub fn obs_get_audio() -> *mut c_void;
    pub fn audio_output_get_sample_rate(audio: *const c_void) -> u32;
    pub fn audio_output_get_channels(audio: *const c_void) -> usize;

    pub fn obs_properties_create() -> *mut c_void;
    pub fn obs_properties_add_list(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        list_type: c_int,
        format: c_int,
    ) -> *mut c_void;
    pub fn obs_property_list_add_string(
        prop: *mut c_void,
        name: *const c_char,
        val: *const c_char,
    ) -> usize;
    pub fn obs_properties_add_path(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        path_type: c_int,
        filter: *const c_char,
        default_path: *const c_char,
    ) -> *mut c_void;
    pub fn obs_properties_add_float_slider(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        min: f64,
        max: f64,
        step: f64,
    ) -> *mut c_void;
    pub fn obs_properties_add_int(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        min: c_int,
        max: c_int,
        step: c_int,
    ) -> *mut c_void;
    pub fn obs_properties_add_bool(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
    ) -> *mut c_void;
    pub fn obs_properties_add_text(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        text_type: c_int,
    ) -> *mut c_void;
    pub fn obs_properties_add_button2(
        props: *mut c_void,
        name: *const c_char,
        text: *const c_char,
        callback: ObsPropertyClicked,
        priv_data: *mut c_void,
    ) -> *mut c_void;
    pub fn obs_properties_get(props: *mut c_void, property: *const c_char) -> *mut c_void;
    pub fn obs_property_set_description(prop: *mut c_void, description: *const c_char);
    pub fn obs_property_set_visible(prop: *mut c_void, visible: bool);
    pub fn obs_property_set_long_description(prop: *mut c_void, long_description: *const c_char);
    pub fn obs_property_set_modified_callback2(
        prop: *mut c_void,
        modified: ObsPropertyModified2,
        priv_data: *mut c_void,
    );
    pub fn obs_source_update_properties(source: *mut c_void);

    pub fn obs_data_set_default_string(data: *mut c_void, name: *const c_char, val: *const c_char);
    pub fn obs_data_set_default_double(data: *mut c_void, name: *const c_char, val: f64);
    pub fn obs_data_set_default_int(data: *mut c_void, name: *const c_char, val: i64);
    pub fn obs_data_set_default_bool(data: *mut c_void, name: *const c_char, val: bool);

    pub fn obs_data_get_string(data: *mut c_void, name: *const c_char) -> *const c_char;
    pub fn obs_data_get_double(data: *mut c_void, name: *const c_char) -> f64;
    pub fn obs_data_get_int(data: *mut c_void, name: *const c_char) -> i64;
    pub fn obs_data_get_bool(data: *mut c_void, name: *const c_char) -> bool;

    pub fn obs_module_load_locale(
        module: *mut c_void,
        default_locale: *const c_char,
        locale: *const c_char,
    ) -> *mut c_void;
    pub fn text_lookup_getstr(
        lookup: *mut c_void,
        lookup_val: *const c_char,
        out: *mut *const c_char,
    ) -> bool;
    pub fn text_lookup_destroy(lookup: *mut c_void);

    pub fn blog(log_level: c_int, format: *const c_char, ...);
}

static MODULE_PTR: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static LOCALE_LOOKUP: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());

pub fn set_module_ptr(module: *mut c_void) {
    MODULE_PTR.store(module, Ordering::SeqCst);
}

pub fn get_module_ptr() -> *mut c_void {
    MODULE_PTR.load(Ordering::SeqCst)
}

pub fn set_locale(locale: *const c_char) {
    let old = LOCALE_LOOKUP.swap(ptr::null_mut(), Ordering::SeqCst);
    if !old.is_null() {
        unsafe { text_lookup_destroy(old) };
    }
    let module = get_module_ptr();
    if module.is_null() {
        return;
    }
    let lookup = unsafe { obs_module_load_locale(module, c"en-US".as_ptr(), locale) };
    LOCALE_LOOKUP.store(lookup, Ordering::SeqCst);
}

pub fn free_locale() {
    let old = LOCALE_LOOKUP.swap(ptr::null_mut(), Ordering::SeqCst);
    if !old.is_null() {
        unsafe { text_lookup_destroy(old) };
    }
}

pub fn lookup_locale_string(key: *const c_char, out: *mut *const c_char) -> bool {
    let lookup = LOCALE_LOOKUP.load(Ordering::SeqCst);
    if lookup.is_null() || key.is_null() || out.is_null() {
        return false;
    }
    unsafe { text_lookup_getstr(lookup, key, out) }
}

pub fn module_text(key: &'static CStr, fallback: &'static CStr) -> *const c_char {
    let mut out: *const c_char = ptr::null();
    if lookup_locale_string(key.as_ptr(), &mut out) && !out.is_null() {
        out
    } else {
        fallback.as_ptr()
    }
}

pub fn obs_log(level: c_int, msg: &str) {
    let sanitized = msg.replace('\0', " ");
    if let Ok(cmsg) = CString::new(sanitized) {
        unsafe {
            blog(level, c"[vocal-fast-obs] %s".as_ptr(), cmsg.as_ptr());
        }
    }
}

pub fn read_cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}
