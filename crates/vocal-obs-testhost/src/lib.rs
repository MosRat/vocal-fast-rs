//! Minimal stub `obs.dll` test host for CI verification of `vocal-fast-obs.dll`
//! without requiring OBS Studio to be installed.

#[cfg(windows)]
mod stub {
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::ptr;
    use std::sync::Mutex;

    pub const MAX_AV_PLANES: usize = 8;

    #[repr(C)]
    pub struct ObsAudioData {
        pub data: [*mut u8; MAX_AV_PLANES],
        pub frames: u32,
        pub timestamp: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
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
        pub enum_active_sources:
            Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void)>,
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
        pub audio_render: Option<
            unsafe extern "C" fn(*mut c_void, *mut u64, *mut c_void, u32, usize, usize) -> bool,
        >,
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
        pub video_get_color_space:
            Option<unsafe extern "C" fn(*mut c_void, usize, *const u32) -> u32>,
        pub filter_add: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    }

    pub struct RegisteredSource {
        pub struct_size: usize,
        pub info: ObsSourceInfo,
    }

    unsafe impl Send for RegisteredSource {}
    unsafe impl Sync for RegisteredSource {}

    #[derive(Default)]
    pub struct StubSettings {
        strings: HashMap<String, CString>,
        doubles: HashMap<String, f64>,
        ints: HashMap<String, i64>,
        bools: HashMap<String, bool>,
        default_strings: HashMap<String, CString>,
        default_doubles: HashMap<String, f64>,
        default_ints: HashMap<String, i64>,
        default_bools: HashMap<String, bool>,
    }

    type ObsPropertyModified2 = Option<
        unsafe extern "C" fn(
            priv_data: *mut c_void,
            props: *mut c_void,
            property: *mut c_void,
            settings: *mut c_void,
        ) -> bool,
    >;
    type ObsPropertyClicked = Option<
        unsafe extern "C" fn(props: *mut c_void, property: *mut c_void, data: *mut c_void) -> bool,
    >;

    #[derive(Default)]
    pub struct StubProperties {
        pub names: Vec<String>,
        pub descriptions: HashMap<String, CString>,
        pub visible: HashMap<String, bool>,
        handles: HashMap<String, *mut StubPropertyHandle>,
        modified_callbacks: HashMap<String, (ObsPropertyModified2, *mut c_void)>,
        button_callbacks: HashMap<String, (ObsPropertyClicked, *mut c_void)>,
        pub list_items: HashMap<String, Vec<(String, String)>>,
    }

    struct StubPropertyHandle {
        props: *mut StubProperties,
        name: String,
    }

    struct StubHostState {
        registered: Option<RegisteredSource>,
        logs: Vec<(i32, String)>,
        sample_rate: u32,
        channels: usize,
        source_property_updates: usize,
    }

    static HOST_STATE: Mutex<StubHostState> = Mutex::new(StubHostState {
        registered: None,
        logs: Vec::new(),
        sample_rate: 48_000,
        channels: 2,
        source_property_updates: 0,
    });

    static DUMMY_AUDIO: u8 = 0;

    fn read_key(ptr: *const c_char) -> String {
        if ptr.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    // --- Test host control exports ---

    #[unsafe(no_mangle)]
    pub extern "C" fn stub_obs_reset(sample_rate: u32, channels: usize) {
        let mut guard = HOST_STATE.lock().unwrap();
        guard.registered = None;
        guard.logs.clear();
        guard.sample_rate = sample_rate;
        guard.channels = channels;
        guard.source_property_updates = 0;
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn stub_obs_source_update_count() -> usize {
        HOST_STATE.lock().unwrap().source_property_updates
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_get_registered(
        out_info: *mut ObsSourceInfo,
        out_size: *mut usize,
    ) -> bool {
        let guard = HOST_STATE.lock().unwrap();
        let Some(reg) = guard.registered.as_ref() else {
            return false;
        };
        if !out_info.is_null() {
            unsafe { out_info.write(reg.info) };
        }
        if !out_size.is_null() {
            unsafe { out_size.write(reg.struct_size) };
        }
        true
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn stub_obs_log_count() -> usize {
        HOST_STATE.lock().unwrap().logs.len()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn stub_obs_settings_create() -> *mut c_void {
        Box::into_raw(Box::new(StubSettings::default())).cast::<c_void>()
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_settings_destroy(settings: *mut c_void) {
        if !settings.is_null() {
            unsafe { drop(Box::from_raw(settings.cast::<StubSettings>())) };
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_settings_set_string(
        settings: *mut c_void,
        name: *const c_char,
        val: *const c_char,
    ) {
        if settings.is_null() || name.is_null() || val.is_null() {
            return;
        }
        let s = unsafe { &mut *settings.cast::<StubSettings>() };
        let value = unsafe { CStr::from_ptr(val) }.to_owned();
        s.strings.insert(read_key(name), value);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_settings_set_bool(
        settings: *mut c_void,
        name: *const c_char,
        val: bool,
    ) {
        if settings.is_null() || name.is_null() {
            return;
        }
        let s = unsafe { &mut *settings.cast::<StubSettings>() };
        s.bools.insert(read_key(name), val);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_settings_set_int(
        settings: *mut c_void,
        name: *const c_char,
        val: i64,
    ) {
        if settings.is_null() || name.is_null() {
            return;
        }
        let s = unsafe { &mut *settings.cast::<StubSettings>() };
        s.ints.insert(read_key(name), val);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_settings_set_double(
        settings: *mut c_void,
        name: *const c_char,
        val: f64,
    ) {
        if settings.is_null() || name.is_null() {
            return;
        }
        let s = unsafe { &mut *settings.cast::<StubSettings>() };
        s.doubles.insert(read_key(name), val);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_settings_get_double(
        settings: *mut c_void,
        name: *const c_char,
    ) -> f64 {
        unsafe { obs_data_get_double(settings, name) }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_properties_count(props: *mut c_void) -> usize {
        if props.is_null() {
            return 0;
        }
        unsafe { &*props.cast::<StubProperties>() }.names.len()
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_property_description(
        props: *mut c_void,
        name: *const c_char,
    ) -> *const c_char {
        if props.is_null() || name.is_null() {
            return c"".as_ptr();
        }
        let p = unsafe { &*props.cast::<StubProperties>() };
        p.descriptions
            .get(&read_key(name))
            .map_or(c"".as_ptr(), |v| v.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_trigger_button(
        props: *mut c_void,
        name: *const c_char,
    ) -> bool {
        if props.is_null() || name.is_null() {
            return false;
        }
        let key = read_key(name);
        let (cb, priv_data, prop_handle) = {
            let p = unsafe { &*props.cast::<StubProperties>() };
            let Some(&(cb, priv_data)) = p.button_callbacks.get(&key) else {
                return false;
            };
            let handle = p
                .handles
                .get(&key)
                .copied()
                .map_or(ptr::null_mut(), |h| h.cast::<c_void>());
            (cb, priv_data, handle)
        };
        cb.is_some_and(|f| unsafe { f(props, prop_handle, priv_data) })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_trigger_modified(
        props: *mut c_void,
        name: *const c_char,
        settings: *mut c_void,
    ) -> bool {
        if props.is_null() || name.is_null() {
            return false;
        }
        let key = read_key(name);
        let (cb, priv_data, prop_handle) = {
            let p = unsafe { &*props.cast::<StubProperties>() };
            let Some(&(cb, priv_data)) = p.modified_callbacks.get(&key) else {
                return false;
            };
            let handle = p
                .handles
                .get(&key)
                .copied()
                .map_or(ptr::null_mut(), |h| h.cast::<c_void>());
            (cb, priv_data, handle)
        };
        cb.is_some_and(|f| unsafe { f(priv_data, props, prop_handle, settings) })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn stub_obs_properties_destroy(props: *mut c_void) {
        if !props.is_null() {
            let boxed = unsafe { Box::from_raw(props.cast::<StubProperties>()) };
            for handle in boxed.handles.into_values() {
                if !handle.is_null() {
                    unsafe { drop(Box::from_raw(handle)) };
                }
            }
        }
    }

    // --- libobs ABI exports imported via `raw-dylib` by vocal-fast-obs.dll ---

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_register_source_s(info: *const ObsSourceInfo, size: usize) {
        if info.is_null() {
            return;
        }
        let info_copy = unsafe { *info };
        let mut guard = HOST_STATE.lock().unwrap();
        guard.registered = Some(RegisteredSource {
            struct_size: size,
            info: info_copy,
        });
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn obs_get_version() -> u32 {
        (33u32 << 24) | 3
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn obs_get_audio() -> *mut c_void {
        (&DUMMY_AUDIO as *const u8) as *mut c_void
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn audio_output_get_sample_rate(_audio: *const c_void) -> u32 {
        HOST_STATE.lock().unwrap().sample_rate
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn audio_output_get_channels(_audio: *const c_void) -> usize {
        HOST_STATE.lock().unwrap().channels
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn obs_properties_create() -> *mut c_void {
        Box::into_raw(Box::new(StubProperties::default())).cast::<c_void>()
    }

    fn add_prop(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
    ) -> *mut c_void {
        if props.is_null() {
            return ptr::null_mut();
        }
        let props_ref = unsafe { &mut *props.cast::<StubProperties>() };
        let key = read_key(name);
        props_ref.names.push(key.clone());
        if !description.is_null() {
            props_ref.descriptions.insert(
                key.clone(),
                unsafe { CStr::from_ptr(description) }.to_owned(),
            );
        }
        props_ref.visible.insert(key.clone(), true);
        let handle = Box::into_raw(Box::new(StubPropertyHandle {
            props: props.cast::<StubProperties>(),
            name: key.clone(),
        }));
        props_ref.handles.insert(key, handle);
        handle.cast::<c_void>()
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_add_list(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        _list_type: c_int,
        _format: c_int,
    ) -> *mut c_void {
        add_prop(props, name, description)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_property_list_add_string(
        prop: *mut c_void,
        name: *const c_char,
        val: *const c_char,
    ) -> usize {
        if prop.is_null() {
            return 0;
        }
        let handle = unsafe { &*prop.cast::<StubPropertyHandle>() };
        let props = unsafe { &mut *handle.props };
        let items = props.list_items.entry(handle.name.clone()).or_default();
        items.push((read_key(name), read_key(val)));
        items.len() - 1
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_add_path(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        _path_type: c_int,
        _filter: *const c_char,
        _default_path: *const c_char,
    ) -> *mut c_void {
        add_prop(props, name, description)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_add_float_slider(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        _min: f64,
        _max: f64,
        _step: f64,
    ) -> *mut c_void {
        add_prop(props, name, description)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_add_int(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        _min: c_int,
        _max: c_int,
        _step: c_int,
    ) -> *mut c_void {
        add_prop(props, name, description)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_add_bool(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
    ) -> *mut c_void {
        add_prop(props, name, description)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_add_text(
        props: *mut c_void,
        name: *const c_char,
        description: *const c_char,
        _text_type: c_int,
    ) -> *mut c_void {
        add_prop(props, name, description)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_add_button2(
        props: *mut c_void,
        name: *const c_char,
        text: *const c_char,
        callback: ObsPropertyClicked,
        priv_data: *mut c_void,
    ) -> *mut c_void {
        let handle = add_prop(props, name, text);
        if !props.is_null() && !name.is_null() {
            let props_ref = unsafe { &mut *props.cast::<StubProperties>() };
            props_ref
                .button_callbacks
                .insert(read_key(name), (callback, priv_data));
        }
        handle
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_properties_get(
        props: *mut c_void,
        property: *const c_char,
    ) -> *mut c_void {
        if props.is_null() || property.is_null() {
            return ptr::null_mut();
        }
        let props_ref = unsafe { &*props.cast::<StubProperties>() };
        props_ref
            .handles
            .get(&read_key(property))
            .copied()
            .map_or(ptr::null_mut(), |h| h.cast::<c_void>())
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_property_set_description(
        prop: *mut c_void,
        description: *const c_char,
    ) {
        if prop.is_null() || description.is_null() {
            return;
        }
        let handle = unsafe { &*prop.cast::<StubPropertyHandle>() };
        let props = unsafe { &mut *handle.props };
        props.descriptions.insert(
            handle.name.clone(),
            unsafe { CStr::from_ptr(description) }.to_owned(),
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_property_set_visible(prop: *mut c_void, visible: bool) {
        if prop.is_null() {
            return;
        }
        let handle = unsafe { &*prop.cast::<StubPropertyHandle>() };
        let props = unsafe { &mut *handle.props };
        props.visible.insert(handle.name.clone(), visible);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn obs_property_set_long_description(
        _prop: *mut c_void,
        _long_description: *const c_char,
    ) {
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_property_set_modified_callback2(
        prop: *mut c_void,
        modified: ObsPropertyModified2,
        priv_data: *mut c_void,
    ) {
        if prop.is_null() {
            return;
        }
        let handle = unsafe { &*prop.cast::<StubPropertyHandle>() };
        let props = unsafe { &mut *handle.props };
        props
            .modified_callbacks
            .insert(handle.name.clone(), (modified, priv_data));
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn obs_source_update_properties(source: *mut c_void) {
        if !source.is_null()
            && let Ok(mut guard) = HOST_STATE.lock()
        {
            guard.source_property_updates += 1;
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_set_default_string(
        data: *mut c_void,
        name: *const c_char,
        val: *const c_char,
    ) {
        if data.is_null() || name.is_null() || val.is_null() {
            return;
        }
        let s = unsafe { &mut *data.cast::<StubSettings>() };
        s.default_strings
            .insert(read_key(name), unsafe { CStr::from_ptr(val) }.to_owned());
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_set_default_double(
        data: *mut c_void,
        name: *const c_char,
        val: f64,
    ) {
        if data.is_null() || name.is_null() {
            return;
        }
        let s = unsafe { &mut *data.cast::<StubSettings>() };
        s.default_doubles.insert(read_key(name), val);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_set_default_int(
        data: *mut c_void,
        name: *const c_char,
        val: i64,
    ) {
        if data.is_null() || name.is_null() {
            return;
        }
        let s = unsafe { &mut *data.cast::<StubSettings>() };
        s.default_ints.insert(read_key(name), val);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_set_default_bool(
        data: *mut c_void,
        name: *const c_char,
        val: bool,
    ) {
        if data.is_null() || name.is_null() {
            return;
        }
        let s = unsafe { &mut *data.cast::<StubSettings>() };
        s.default_bools.insert(read_key(name), val);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_get_string(
        data: *mut c_void,
        name: *const c_char,
    ) -> *const c_char {
        if data.is_null() || name.is_null() {
            return c"".as_ptr();
        }
        let s = unsafe { &*data.cast::<StubSettings>() };
        let key = read_key(name);
        s.strings
            .get(&key)
            .or_else(|| s.default_strings.get(&key))
            .map_or(c"".as_ptr(), |v| v.as_ptr())
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_get_double(data: *mut c_void, name: *const c_char) -> f64 {
        if data.is_null() || name.is_null() {
            return 0.0;
        }
        let s = unsafe { &*data.cast::<StubSettings>() };
        let key = read_key(name);
        s.doubles
            .get(&key)
            .or_else(|| s.default_doubles.get(&key))
            .copied()
            .unwrap_or(0.0)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_get_int(data: *mut c_void, name: *const c_char) -> i64 {
        if data.is_null() || name.is_null() {
            return 0;
        }
        let s = unsafe { &*data.cast::<StubSettings>() };
        let key = read_key(name);
        s.ints
            .get(&key)
            .or_else(|| s.default_ints.get(&key))
            .copied()
            .unwrap_or(0)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn obs_data_get_bool(data: *mut c_void, name: *const c_char) -> bool {
        if data.is_null() || name.is_null() {
            return false;
        }
        let s = unsafe { &*data.cast::<StubSettings>() };
        let key = read_key(name);
        s.bools
            .get(&key)
            .or_else(|| s.default_bools.get(&key))
            .copied()
            .unwrap_or(false)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn obs_module_load_locale(
        _module: *mut c_void,
        _default_locale: *const c_char,
        _locale: *const c_char,
    ) -> *mut c_void {
        ptr::null_mut()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn text_lookup_getstr(
        _lookup: *mut c_void,
        _lookup_val: *const c_char,
        _out: *mut *const c_char,
    ) -> bool {
        false
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn text_lookup_destroy(_lookup: *mut c_void) {}

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn blog(log_level: c_int, format: *const c_char) {
        let msg = read_key(format);
        if let Ok(mut guard) = HOST_STATE.lock() {
            guard.logs.push((log_level, msg));
        }
    }
}

#[cfg(windows)]
pub use stub::{ObsAudioData, ObsSourceInfo};
