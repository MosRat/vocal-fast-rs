//! OBS Studio audio filter implementation (`vocal_fast_voice_changer`).
//!
//! All callbacks catch Rust panics before crossing `extern "C"`, and
//! `filter_audio` performs zero heap allocations and takes zero locks.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use crate::core_loader::{LoadedCore, acquire_core, with_core};
use crate::obs_ffi::{
    LOG_WARNING, MAX_AV_PLANES, OBS_COMBO_FORMAT_STRING, OBS_COMBO_TYPE_LIST, OBS_PATH_FILE,
    OBS_SOURCE_AUDIO, OBS_SOURCE_TYPE_FILTER, OBS_TEXT_INFO, ObsAudioData, ObsSourceInfo,
    audio_output_get_channels, audio_output_get_sample_rate, module_text, obs_data_get_bool,
    obs_data_get_double, obs_data_get_int, obs_data_get_string, obs_data_set_default_bool,
    obs_data_set_default_double, obs_data_set_default_int, obs_data_set_default_string,
    obs_get_audio, obs_log, obs_properties_add_bool, obs_properties_add_button2,
    obs_properties_add_float_slider, obs_properties_add_int, obs_properties_add_list,
    obs_properties_add_path, obs_properties_add_text, obs_properties_create, obs_properties_get,
    obs_property_list_add_string, obs_property_set_description, obs_property_set_long_description,
    obs_property_set_modified_callback2, obs_property_set_visible, obs_register_source_s,
    obs_source_update_properties, read_cstr,
};
use crate::vf_abi::{VfConversionControls, VfProcessReport, VfSession, VfSessionStatus, VfStatus};

const MODEL_CUSTOM_SENTINEL: &str = "__custom__";
const DEFAULT_COMPUTE_MARGIN_MS: u32 = 30;
const MIN_COMPUTE_MARGIN_MS: u32 = 5;
const MAX_COMPUTE_MARGIN_MS: u32 = 100;
const DEFAULT_OBS_RMS_MIX_RATE: f64 = 0.30;
const DEFAULT_RESPONSE_THRESHOLD_DB: f64 = -60.0;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelCatalogLite {
    #[serde(default)]
    entries: Vec<ModelEntryLite>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelComponentLite {
    #[serde(default)]
    present: bool,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelComponentsLite {
    #[serde(default)]
    synth: ModelComponentLite,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelEntryLite {
    path: String,
    #[serde(default)]
    display_name: String,
    #[serde(default)]
    components: ModelComponentsLite,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BackendCatalogLite {
    #[serde(default)]
    backends: Vec<BackendEntryLite>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BackendEntryLite {
    backend: String,
    available: bool,
    #[serde(default)]
    reason: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StatusJsonLite {
    state: String,
    nominal_latency_ms: f64,
    processing_ms: f64,
    processing_load_percent: f64,
    #[serde(default)]
    underflow_ms_per_second: f64,
    #[serde(default)]
    last_error: Option<String>,
    #[serde(default)]
    dll_conflict_detected: bool,
    #[serde(default = "default_true")]
    supports_retrieval: bool,
}

#[derive(Clone, Eq, PartialEq)]
struct SubmittedEngineConfig {
    model_path: String,
    backend: String,
    profile: String,
    speaker_id: i32,
    compute_margin_ms: u32,
}

/// Wakes only while an asynchronous model load is in progress and notifies OBS
/// once via `obs_source_update_properties` when loading settles, without ever
/// polling on the audio thread or outliving `FilterInstance`.
struct StatusWatcher {
    state: Arc<(Mutex<WatcherState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

struct WatcherState {
    watching: bool,
    seen_loading: bool,
    prior_state: i32,
    pending_since: Instant,
    shutdown: bool,
}

impl StatusWatcher {
    fn new(core: Arc<LoadedCore>, session: *mut VfSession, source: *mut c_void) -> Self {
        let state = Arc::new((
            Mutex::new(WatcherState {
                watching: false,
                seen_loading: false,
                prior_state: crate::vf_abi::VfSessionState::Idle as i32,
                pending_since: Instant::now(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_state = Arc::clone(&state);
        let session_addr = session as usize;
        let source_addr = source as usize;
        let handle = thread::Builder::new()
            .name("vocal-obs-status-watch".into())
            .spawn(move || {
                let (lock, condvar) = &*worker_state;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    while !guard.watching && !guard.shutdown {
                        guard = condvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    if guard.shutdown {
                        break;
                    }
                    drop(guard);

                    let mut status = VfSessionStatus::default();
                    let session_ptr = session_addr as *mut VfSession;
                    let rc = unsafe { (core.api.session_get_status)(session_ptr, &mut status) };
                    let is_loading = rc == VfStatus::Ok
                        && status.state == crate::vf_abi::VfSessionState::Loading as i32;

                    guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.shutdown {
                        break;
                    }
                    if is_loading {
                        let first_loading = !guard.seen_loading;
                        guard.seen_loading = true;
                        if first_loading {
                            drop(guard);
                            unsafe {
                                obs_source_update_properties(source_addr as *mut c_void);
                            }
                            guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.shutdown {
                                break;
                            }
                        }
                        let (next_guard, _) = condvar
                            .wait_timeout(guard, Duration::from_millis(250))
                            .unwrap_or_else(|e| e.into_inner());
                        guard = next_guard;
                        continue;
                    }
                    let unchanged_before_loading =
                        rc == VfStatus::Ok && status.state == guard.prior_state;
                    if !guard.seen_loading
                        && unchanged_before_loading
                        && guard.pending_since.elapsed() < Duration::from_millis(1500)
                    {
                        // Coordinator thread may not have transitioned into Loading yet.
                        let (next_guard, _) = condvar
                            .wait_timeout(guard, Duration::from_millis(25))
                            .unwrap_or_else(|e| e.into_inner());
                        guard = next_guard;
                        continue;
                    }
                    guard.watching = false;
                    guard.seen_loading = false;
                    drop(guard);
                    unsafe {
                        obs_source_update_properties(source_addr as *mut c_void);
                    }
                    guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            })
            .ok();
        Self { state, handle }
    }

    fn notify_loading(&self, prior_state: i32) {
        let (lock, condvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.shutdown {
            guard.watching = true;
            guard.seen_loading = false;
            guard.prior_state = prior_state;
            guard.pending_since = Instant::now();
            condvar.notify_one();
        }
    }
}

impl Drop for StatusWatcher {
    fn drop(&mut self) {
        let (lock, condvar) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            guard.watching = false;
            condvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct LiveSessionView {
    core: Arc<LoadedCore>,
    /// Protected by a mutex so `FilterInstance::drop` waits for any in-flight
    /// status query from an OBS property callback before calling `session_destroy`.
    session: Mutex<Option<usize>>,
}

const UNAVAILABLE_TOKEN: usize = usize::MAX;
static NEXT_CALLBACK_TOKEN: AtomicUsize = AtomicUsize::new(1);
static LIVE_INSTANCES: OnceLock<Mutex<HashMap<usize, Arc<LiveSessionView>>>> = OnceLock::new();

fn live_instances() -> &'static Mutex<HashMap<usize, Arc<LiveSessionView>>> {
    LIVE_INSTANCES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_live_view(token_ptr: *mut c_void) -> Option<Arc<LiveSessionView>> {
    let token = token_ptr as usize;
    if token == 0 || token == UNAVAILABLE_TOKEN {
        return None;
    }
    live_instances()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&token)
        .cloned()
}

struct FilterInstance {
    // Field order: stop and join `status_watcher` BEFORE clearing `live_view`
    // and destroying `session`, and keep `core` alive until after `Drop` calls
    // `session_destroy`.
    status_watcher: Option<StatusWatcher>,
    callback_token: usize,
    live_view: Option<Arc<LiveSessionView>>,
    core: Option<Arc<LoadedCore>>,
    session: *mut VfSession,
    sample_rate: u32,
    channels: u16,
    compensate_timestamp: AtomicBool,
    last_engine_config: Mutex<Option<SubmittedEngineConfig>>,
}

impl Drop for FilterInstance {
    fn drop(&mut self) {
        // Detach the property callback token first so any subsequent callback
        // arriving after `filter_destroy` safely observes a closed instance.
        if self.callback_token != 0 {
            live_instances()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.callback_token);
        }
        // Always stop and join the status watcher before destroying `session`
        // or releasing `source`.
        self.status_watcher.take();
        // Wait for any in-flight property callback holding `live_view.session`
        // and clear the handle before destroying the underlying `VfSession`.
        if let Some(view) = self.live_view.take() {
            let mut guard = view.session.lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }
        if let Some(core) = self.core.as_ref()
            && !self.session.is_null()
        {
            unsafe {
                (core.api.session_destroy)(self.session);
            }
            self.session = ptr::null_mut();
        }
    }
}

pub fn register_voice_filter() {
    let mut info: ObsSourceInfo = unsafe { std::mem::zeroed() };
    info.id = c"vocal_fast_voice_changer".as_ptr();
    info.type_ = OBS_SOURCE_TYPE_FILTER;
    info.output_flags = OBS_SOURCE_AUDIO;
    info.get_name = Some(filter_get_name);
    info.create = Some(filter_create);
    info.destroy = Some(filter_destroy);
    info.get_defaults = Some(filter_get_defaults);
    info.get_properties = Some(filter_get_properties);
    info.update = Some(filter_update);
    info.filter_audio = Some(filter_audio);

    unsafe {
        obs_register_source_s(&info, std::mem::size_of::<ObsSourceInfo>());
    }
}

unsafe extern "C" fn filter_get_name(_type_data: *mut c_void) -> *const c_char {
    std::panic::catch_unwind(|| module_text(c"VocalFast.FilterName", c"Vocal Fast Voice Changer"))
        .unwrap_or_else(|_| c"Vocal Fast Voice Changer".as_ptr())
}

unsafe extern "C" fn filter_get_defaults(settings: *mut c_void) {
    let _ = std::panic::catch_unwind(|| {
        if settings.is_null() {
            return;
        }
        unsafe {
            obs_data_set_default_string(settings, c"model_choice".as_ptr(), c"".as_ptr());
            obs_data_set_default_string(settings, c"custom_model_path".as_ptr(), c"".as_ptr());
            obs_data_set_default_string(settings, c"backend".as_ptr(), c"auto".as_ptr());
            obs_data_set_default_string(settings, c"profile".as_ptr(), c"realtime_44960".as_ptr());
            obs_data_set_default_int(settings, c"speaker_id".as_ptr(), 0);
            obs_data_set_default_int(
                settings,
                c"compute_margin_ms".as_ptr(),
                i64::from(DEFAULT_COMPUTE_MARGIN_MS),
            );
            obs_data_set_default_bool(settings, c"bypass".as_ptr(), false);
            obs_data_set_default_double(settings, c"pitch_semitones".as_ptr(), 0.0);
            obs_data_set_default_bool(settings, c"auto_pitch_enabled".as_ptr(), true);
            obs_data_set_default_double(settings, c"auto_pitch_target_hz".as_ptr(), 255.0);
            obs_data_set_default_double(settings, c"index_ratio".as_ptr(), 0.0);
            obs_data_set_default_double(settings, c"protect".as_ptr(), 0.33);
            obs_data_set_default_double(
                settings,
                c"rms_mix_rate".as_ptr(),
                DEFAULT_OBS_RMS_MIX_RATE,
            );
            obs_data_set_default_double(
                settings,
                c"response_threshold_db".as_ptr(),
                DEFAULT_RESPONSE_THRESHOLD_DB,
            );
            obs_data_set_default_bool(settings, c"compensate_timestamp".as_ptr(), false);
        }
    });
}

unsafe extern "C" fn filter_get_properties(data: *mut c_void) -> *mut c_void {
    std::panic::catch_unwind(|| unsafe { build_properties(data) })
        .unwrap_or_else(|_| unsafe { obs_properties_create() })
}

unsafe fn build_properties(data: *mut c_void) -> *mut c_void {
    let props = unsafe { obs_properties_create() };
    // Never pass raw `FilterInstance*` to OBS property callbacks because OBS
    // may destroy the filter before destroying an open properties dialog.
    // Pass an opaque registry token that safely resolves to `None` after teardown.
    let callback_token_ptr = if data.is_null() {
        ptr::null_mut()
    } else {
        unsafe { (&*(data.cast::<FilterInstance>())).callback_token as *mut c_void }
    };

    // libobs substitutes context->data for null callback private data.
    let callback_token_ptr = if callback_token_ptr.is_null() {
        UNAVAILABLE_TOKEN as *mut c_void
    } else {
        callback_token_ptr
    };

    // Live status & A/V sync guidance banner + explicit refresh button.
    let status_text = format_status_banner_for_token(callback_token_ptr);
    if let Ok(c_status) = CString::new(status_text) {
        unsafe {
            obs_properties_add_text(
                props,
                c"status_info".as_ptr(),
                c_status.as_ptr(),
                OBS_TEXT_INFO,
            );
        }
    }
    unsafe {
        obs_properties_add_button2(
            props,
            c"refresh_status".as_ptr(),
            module_text(c"VocalFast.RefreshStatus", c"Refresh Status"),
            Some(on_refresh_status_clicked),
            callback_token_ptr,
        );
    }

    // Voice model selector populated from the shared model library.
    let model_list = unsafe {
        obs_properties_add_list(
            props,
            c"model_choice".as_ptr(),
            module_text(c"VocalFast.Model", c"Voice Model"),
            OBS_COMBO_TYPE_LIST,
            OBS_COMBO_FORMAT_STRING,
        )
    };
    unsafe {
        obs_property_list_add_string(
            model_list,
            module_text(c"VocalFast.ModelNone", c"None (Passthrough)"),
            c"".as_ptr(),
        );
    }
    for (label, path) in list_library_models() {
        if let (Ok(c_label), Ok(c_path)) = (CString::new(label), CString::new(path)) {
            unsafe {
                obs_property_list_add_string(model_list, c_label.as_ptr(), c_path.as_ptr());
            }
        }
    }
    if let Ok(sentinel) = CString::new(MODEL_CUSTOM_SENTINEL) {
        unsafe {
            obs_property_list_add_string(
                model_list,
                module_text(c"VocalFast.ModelCustom", c"Custom file path..."),
                sentinel.as_ptr(),
            );
        }
    }

    unsafe {
        obs_property_set_modified_callback2(
            model_list,
            Some(on_property_modified),
            callback_token_ptr,
        );
        let custom_path_prop = obs_properties_add_path(
            props,
            c"custom_model_path".as_ptr(),
            module_text(c"VocalFast.CustomModelPath", c"Custom Model File"),
            OBS_PATH_FILE,
            c"Voice Models (*.vfr *.vfrm *.json);;All Files (*.*)".as_ptr(),
            c"".as_ptr(),
        );
        obs_property_set_modified_callback2(
            custom_path_prop,
            Some(on_property_modified),
            callback_token_ptr,
        );
    }

    // Processing backend selector with availability annotations.
    let backend_list = unsafe {
        obs_properties_add_list(
            props,
            c"backend".as_ptr(),
            module_text(c"VocalFast.Backend", c"Processing Backend"),
            OBS_COMBO_TYPE_LIST,
            OBS_COMBO_FORMAT_STRING,
        )
    };
    let availability = list_backend_availability();
    unsafe {
        obs_property_list_add_string(
            backend_list,
            module_text(c"VocalFast.BackendAuto", c"Auto (Recommended)"),
            c"auto".as_ptr(),
        );
    }
    for (key, fallback_label, id) in [
        (c"VocalFast.BackendTensorRt", c"TensorRT RTX", "tensorRtRtx"),
        (c"VocalFast.BackendDirectMl", c"DirectML", "directMl"),
        (c"VocalFast.BackendCpu", c"CPU", "rvcCpu"),
        (
            c"VocalFast.BackendPassthrough",
            c"Passthrough (Test)",
            "passthrough",
        ),
    ] {
        let display_base = read_cstr(module_text(key, fallback_label));
        let label = match availability.iter().find(|entry| entry.backend == id) {
            Some(entry) if !entry.available => {
                let reason = entry.reason.as_deref().unwrap_or("unavailable");
                format!("{display_base} ({reason})")
            }
            _ => display_base,
        };
        if let (Ok(c_label), Ok(c_id)) = (CString::new(label), CString::new(id)) {
            unsafe {
                obs_property_list_add_string(backend_list, c_label.as_ptr(), c_id.as_ptr());
            }
        }
    }

    let modern_profiles = lookup_live_view(callback_token_ptr)
        .map(|view| view.core.api.abi_minor >= 2)
        .unwrap_or_else(|| acquire_core().is_ok_and(|core| core.api.abi_minor >= 2));
    // Latency profile selector.
    let profile_list = unsafe {
        obs_properties_add_list(
            props,
            c"profile".as_ptr(),
            module_text(c"VocalFast.Profile", c"Latency Profile"),
            OBS_COMBO_TYPE_LIST,
            OBS_COMBO_FORMAT_STRING,
        )
    };
    unsafe {
        obs_property_set_modified_callback2(
            backend_list,
            Some(on_property_modified),
            callback_token_ptr,
        );
        obs_property_set_modified_callback2(
            profile_list,
            Some(on_property_modified),
            callback_token_ptr,
        );
        obs_property_list_add_string(
            profile_list,
            module_text(c"VocalFast.ProfileRealtime", c"Realtime (44960)"),
            c"realtime_44960".as_ptr(),
        );
        if modern_profiles {
            obs_property_list_add_string(
                profile_list,
                module_text(c"VocalFast.ProfileLowLatency", c"Low Latency"),
                c"low_latency".as_ptr(),
            );
            obs_property_list_add_string(
                profile_list,
                module_text(c"VocalFast.ProfileBalanced", c"Balanced"),
                c"balanced".as_ptr(),
            );
        }
        let margin_prop = obs_properties_add_int(
            props,
            c"compute_margin_ms".as_ptr(),
            module_text(c"VocalFast.ComputeMargin", c"Compute Buffer Margin (ms)"),
            MIN_COMPUTE_MARGIN_MS as i32,
            MAX_COMPUTE_MARGIN_MS as i32,
            5,
        );
        obs_property_set_long_description(
            margin_prop,
            module_text(
                c"VocalFast.ComputeMarginTip",
                c"Extra output buffer headroom to absorb GPU contention (e.g. NVENC encoding). Increase if Status reports underflow; lower slightly to reduce latency.",
            ),
        );
        obs_property_set_modified_callback2(
            margin_prop,
            Some(on_property_modified),
            callback_token_ptr,
        );

        obs_properties_add_int(
            props,
            c"speaker_id".as_ptr(),
            module_text(c"VocalFast.SpeakerId", c"Speaker ID"),
            0,
            100,
            1,
        );
        let bypass_prop = obs_properties_add_bool(
            props,
            c"bypass".as_ptr(),
            module_text(c"VocalFast.Bypass", c"Bypass (Pass original audio)"),
        );
        obs_property_set_modified_callback2(
            bypass_prop,
            Some(on_property_modified),
            callback_token_ptr,
        );
        let pitch_prop = obs_properties_add_float_slider(
            props,
            c"pitch_semitones".as_ptr(),
            module_text(c"VocalFast.Pitch", c"Additional Pitch Shift (semitones)"),
            -24.0,
            24.0,
            0.1,
        );
        obs_property_set_long_description(
            pitch_prop,
            module_text(
                c"VocalFast.PitchTip",
                c"When Automatic Pitch Matching is enabled, this shift is added on top of the matched pitch (set to 0 to match Target Pitch directly). When disabled, shifts your voice directly in semitones.",
            ),
        );
        let auto_pitch_prop = obs_properties_add_bool(
            props,
            c"auto_pitch_enabled".as_ptr(),
            module_text(c"VocalFast.AutoPitchEnabled", c"Automatic Pitch Matching"),
        );
        obs_property_set_modified_callback2(
            auto_pitch_prop,
            Some(on_property_modified),
            callback_token_ptr,
        );
        obs_properties_add_float_slider(
            props,
            c"auto_pitch_target_hz".as_ptr(),
            module_text(c"VocalFast.AutoPitchTarget", c"Target Pitch (Hz)"),
            50.0,
            1200.0,
            1.0,
        );
        let recalibrate_prop = obs_properties_add_button2(
            props,
            c"recalibrate_pitch".as_ptr(),
            module_text(c"VocalFast.RecalibratePitch", c"Recalibrate Pitch"),
            Some(on_recalibrate_pitch_clicked),
            callback_token_ptr,
        );
        obs_property_set_long_description(
            recalibrate_prop,
            module_text(
                c"VocalFast.RecalibratePitchTip",
                c"Clears the locked automatic pitch match so the next ~0.5 s of normal speech recalibrates without interrupting audio.",
            ),
        );
        let recalibrate_supported = if let Some(view) = lookup_live_view(callback_token_ptr) {
            view.core.session_recalibrate_pitch.is_some()
        } else {
            acquire_core().map_or(true, |loaded| loaded.session_recalibrate_pitch.is_some())
        };
        if !recalibrate_supported {
            obs_property_set_visible(recalibrate_prop, false);
        }
        obs_properties_add_float_slider(
            props,
            c"index_ratio".as_ptr(),
            module_text(c"VocalFast.IndexRatio", c"Index Ratio"),
            0.0,
            1.0,
            0.01,
        );
        obs_properties_add_float_slider(
            props,
            c"protect".as_ptr(),
            module_text(c"VocalFast.Protect", c"Unvoiced Protect"),
            0.0,
            1.0,
            0.01,
        );
        let rms_prop = obs_properties_add_float_slider(
            props,
            c"rms_mix_rate".as_ptr(),
            module_text(c"VocalFast.RmsMixRate", c"RMS Mix Rate"),
            0.0,
            1.0,
            0.01,
        );
        obs_property_set_long_description(
            rms_prop,
            module_text(
                c"VocalFast.RmsMixRateTip",
                c"Blends original microphone loudness (0.0) with synthesizer loudness (1.0). Lower values (e.g. 0.25-0.40) keep speech dynamics natural and reduce quiet breath noise.",
            ),
        );
        let gate_prop = obs_properties_add_float_slider(
            props,
            c"response_threshold_db".as_ptr(),
            module_text(c"VocalFast.ResponseThreshold", c"Input Silence Gate (dB)"),
            -60.0,
            0.0,
            1.0,
        );
        obs_property_set_long_description(
            gate_prop,
            module_text(
                c"VocalFast.ResponseThresholdTip",
                c"Smoothly attenuates microphone breath and background noise below this level before output. Set to -60 dB to disable; try -45 to -35 dB to mute idle breath noise.",
            ),
        );
        // Hide the silence gate control if running against an older ABI 1.1
        // core DLL that does not export `vf_core_session_set_controls_json`.
        let gate_supported = if let Some(view) = lookup_live_view(callback_token_ptr) {
            view.core.session_set_controls_json.is_some()
        } else {
            acquire_core().map_or(true, |loaded| loaded.session_set_controls_json.is_some())
        };
        if !gate_supported {
            obs_property_set_visible(gate_prop, false);
        }

        let ts_prop = obs_properties_add_bool(
            props,
            c"compensate_timestamp".as_ptr(),
            module_text(
                c"VocalFast.CompensateTimestamp",
                c"Compensate Audio Timestamp (increases OBS global audio buffering)",
            ),
        );
        obs_property_set_long_description(
            ts_prop,
            module_text(
                c"VocalFast.CompensateTimestampTip",
                c"Disabled by default so OBS keeps 0 ms extra global audio buffering. For A/V sync, prefer adding Render Delay (+latency ms) on your webcam or Sync Offset (-latency ms) on this mic.",
            ),
        );
    }

    props
}

unsafe fn update_status_banner_property(props: *mut c_void, token_ptr: *mut c_void) {
    if props.is_null() {
        return;
    }
    let status_prop = unsafe { obs_properties_get(props, c"status_info".as_ptr()) };
    if status_prop.is_null() {
        return;
    }
    let banner = format_status_banner_for_token(token_ptr);
    if let Ok(c_banner) = CString::new(banner) {
        unsafe {
            obs_property_set_description(status_prop, c_banner.as_ptr());
        }
    }
}

unsafe extern "C" fn on_refresh_status_clicked(
    props: *mut c_void,
    _property: *mut c_void,
    data: *mut c_void,
) -> bool {
    std::panic::catch_unwind(|| unsafe {
        update_status_banner_property(props, data);
        true
    })
    .unwrap_or(false)
}

unsafe extern "C" fn on_recalibrate_pitch_clicked(
    props: *mut c_void,
    _property: *mut c_void,
    data: *mut c_void,
) -> bool {
    std::panic::catch_unwind(|| unsafe {
        if let Some(view) = lookup_live_view(data)
            && let Some(recalibrate) = view.core.session_recalibrate_pitch
        {
            let guard = view.session.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(session_addr) = *guard {
                let rc = recalibrate(session_addr as *mut VfSession);
                if rc != VfStatus::Ok {
                    obs_log(
                        LOG_WARNING,
                        &format!("pitch recalibration request rejected (status={rc:?})"),
                    );
                }
            }
        }
        update_status_banner_property(props, data);
        true
    })
    .unwrap_or(false)
}

unsafe extern "C" fn on_property_modified(
    priv_data: *mut c_void,
    props: *mut c_void,
    _property: *mut c_void,
    settings: *mut c_void,
) -> bool {
    std::panic::catch_unwind(|| unsafe {
        if !props.is_null() && !settings.is_null() {
            let model_choice = read_cstr(obs_data_get_string(settings, c"model_choice".as_ptr()));
            let custom_prop = obs_properties_get(props, c"custom_model_path".as_ptr());
            if !custom_prop.is_null() {
                obs_property_set_visible(custom_prop, model_choice == MODEL_CUSTOM_SENTINEL);
            }

            let auto_pitch = obs_data_get_bool(settings, c"auto_pitch_enabled".as_ptr());
            let target_prop = obs_properties_get(props, c"auto_pitch_target_hz".as_ptr());
            if !target_prop.is_null() {
                obs_property_set_visible(target_prop, auto_pitch);
            }
            let recal_prop = obs_properties_get(props, c"recalibrate_pitch".as_ptr());
            if !recal_prop.is_null() {
                let recal_supported = if let Some(view) = lookup_live_view(priv_data) {
                    view.core.session_recalibrate_pitch.is_some()
                } else {
                    acquire_core().map_or(true, |loaded| loaded.session_recalibrate_pitch.is_some())
                };
                obs_property_set_visible(recal_prop, auto_pitch && recal_supported);
            }
            let pitch_prop = obs_properties_get(props, c"pitch_semitones".as_ptr());
            if !pitch_prop.is_null() {
                let label = if auto_pitch {
                    module_text(c"VocalFast.Pitch", c"Additional Pitch Shift (semitones)")
                } else {
                    module_text(c"VocalFast.PitchDirect", c"Pitch Shift (semitones)")
                };
                obs_property_set_description(pitch_prop, label);
            }
        }
        update_status_banner_property(props, priv_data);
        true
    })
    .unwrap_or(false)
}

unsafe extern "C" fn filter_create(settings: *mut c_void, source: *mut c_void) -> *mut c_void {
    std::panic::catch_unwind(|| unsafe {
        let audio = obs_get_audio();
        let sample_rate = if audio.is_null() {
            48_000
        } else {
            let sr = audio_output_get_sample_rate(audio);
            if sr == 0 { 48_000 } else { sr }
        };
        let channels = if audio.is_null() {
            2
        } else {
            let ch = audio_output_get_channels(audio);
            if ch == 0 || ch > MAX_AV_PLANES {
                2
            } else {
                ch as u16
            }
        };

        let (core, session) = match acquire_core() {
            Ok(loaded) => {
                let mut session: *mut VfSession = ptr::null_mut();
                let rc = (loaded.api.session_create)(loaded.core, &mut session);
                if rc == VfStatus::Ok && !session.is_null() {
                    (Some(loaded), session)
                } else {
                    obs_log(
                        LOG_WARNING,
                        &format!("failed to create vocal-fast session (status={rc:?})"),
                    );
                    (None, ptr::null_mut())
                }
            }
            Err(_) => (None, ptr::null_mut()),
        };

        let (callback_token, live_view) = match (core.as_ref(), session.is_null()) {
            (Some(loaded), false) => {
                let mut token = NEXT_CALLBACK_TOKEN.fetch_add(1, Ordering::Relaxed);
                while token == 0 || token == UNAVAILABLE_TOKEN {
                    token = NEXT_CALLBACK_TOKEN.fetch_add(1, Ordering::Relaxed);
                }
                let view = Arc::new(LiveSessionView {
                    core: Arc::clone(loaded),
                    session: Mutex::new(Some(session as usize)),
                });
                live_instances()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(token, Arc::clone(&view));
                (token, Some(view))
            }
            _ => (0, None),
        };

        let status_watcher = match (core.as_ref(), session.is_null(), source.is_null()) {
            (Some(loaded), false, false) => {
                Some(StatusWatcher::new(Arc::clone(loaded), session, source))
            }
            _ => None,
        };

        let instance = Box::new(FilterInstance {
            status_watcher,
            callback_token,
            live_view,
            core,
            session,
            sample_rate,
            channels,
            compensate_timestamp: AtomicBool::new(false),
            last_engine_config: Mutex::new(None),
        });
        // Apply settings BEFORE `Box::into_raw` so any panic drops `instance`
        // (destroying its session and releasing `Arc<LoadedCore>`).
        if !settings.is_null() {
            apply_settings(&instance, settings);
        }
        Box::into_raw(instance).cast::<c_void>()
    })
    .unwrap_or(ptr::null_mut())
}

unsafe extern "C" fn filter_destroy(data: *mut c_void) {
    let _ = std::panic::catch_unwind(|| {
        if data.is_null() {
            return;
        }
        // `Drop` calls `session_destroy` before releasing `Arc<LoadedCore>`.
        let _instance = unsafe { Box::from_raw(data.cast::<FilterInstance>()) };
    });
}

unsafe extern "C" fn filter_update(data: *mut c_void, settings: *mut c_void) {
    let _ = std::panic::catch_unwind(|| {
        if data.is_null() || settings.is_null() {
            return;
        }
        let instance = unsafe { &*(data.cast::<FilterInstance>()) };
        unsafe {
            apply_settings(instance, settings);
        }
    });
}

fn compatible_profile(profile: &str, minor: u32) -> &str {
    match (minor, profile) {
        (0..=1, "balanced") => "rvc_webui_legacy",
        (0..=1, "low_latency") => "realtime_44960",
        _ => profile,
    }
}

#[test]
fn unavailable_callback_token_preserves_runtime_banner() {
    assert_eq!(
        format_status_banner_for_token(UNAVAILABLE_TOKEN as *mut c_void),
        format_status_banner_for_token(ptr::null_mut())
    );
}

#[test]
fn abi_11_profiles_fall_back_without_changing_modern_requests() {
    for (name, legacy) in [
        ("balanced", "rvc_webui_legacy"),
        ("low_latency", "realtime_44960"),
    ] {
        assert_eq!(compatible_profile(name, 1), legacy);
        assert_eq!(compatible_profile(name, 2), name);
    }
}

fn submit_configure_with_index_fallback(
    payload: &serde_json::Value,
    index_ratio: f32,
    mut submit: impl FnMut(&str) -> VfStatus,
) -> (VfStatus, bool) {
    let rc = submit(&payload.to_string());
    if rc != VfStatus::Ok && index_ratio > 0.0 {
        let mut clamped = payload.clone();
        clamped["conversion"]["indexRatio"] = json!(0.0);
        let retry_rc = submit(&clamped.to_string());
        if retry_rc == VfStatus::Ok {
            return (retry_rc, true);
        }
        return (retry_rc, false);
    }
    (rc, false)
}

#[test]
fn configure_retries_zero_index_ratio_when_same_indexless_engine_rejects() {
    let payload = json!({
        "conversion": {
            "pitchSemitones": 2.0,
            "indexRatio": 0.5,
        },
        "backend": "tensorRtRtx",
        "bypass": true,
    });
    let mut seen_ratios = Vec::new();
    let (rc, clamped) = submit_configure_with_index_fallback(&payload, 0.5, |raw| {
        let parsed: serde_json::Value = serde_json::from_str(raw).unwrap();
        let ratio = parsed["conversion"]["indexRatio"].as_f64().unwrap();
        seen_ratios.push(ratio);
        if ratio > 0.0 {
            VfStatus::SessionError
        } else {
            VfStatus::Ok
        }
    });
    assert_eq!(rc, VfStatus::Ok);
    assert!(clamped);
    assert_eq!(seen_ratios, vec![0.5, 0.0]);
}

unsafe fn apply_settings(instance: &FilterInstance, settings: *mut c_void) {
    let compensate_ts = unsafe { obs_data_get_bool(settings, c"compensate_timestamp".as_ptr()) };
    instance
        .compensate_timestamp
        .store(compensate_ts, Ordering::Release);

    let Some(core) = instance.core.as_ref() else {
        return;
    };
    let api = core.api;
    if instance.session.is_null() {
        return;
    }

    let model_choice =
        unsafe { read_cstr(obs_data_get_string(settings, c"model_choice".as_ptr())) };
    let custom_model =
        unsafe { read_cstr(obs_data_get_string(settings, c"custom_model_path".as_ptr())) };
    let model_path = if model_choice == MODEL_CUSTOM_SENTINEL {
        custom_model.trim().to_owned()
    } else {
        model_choice.trim().to_owned()
    };

    let backend = unsafe { read_cstr(obs_data_get_string(settings, c"backend".as_ptr())) };
    let profile = unsafe { read_cstr(obs_data_get_string(settings, c"profile".as_ptr())) };
    let mapped = compatible_profile(&profile, api.abi_minor);
    if mapped != profile {
        obs_log(
            LOG_WARNING,
            &format!("Profile {profile} requires ABI 1.2+. Using {mapped} on this runtime."),
        );
    }
    let profile = mapped.to_owned();
    let speaker_id = unsafe { obs_data_get_int(settings, c"speaker_id".as_ptr()) } as i32;
    let raw_margin = unsafe { obs_data_get_int(settings, c"compute_margin_ms".as_ptr()) };
    let compute_margin_ms = if raw_margin <= 0 {
        DEFAULT_COMPUTE_MARGIN_MS
    } else {
        (raw_margin as u32).clamp(MIN_COMPUTE_MARGIN_MS, MAX_COMPUTE_MARGIN_MS)
    };
    let bypass = unsafe { obs_data_get_bool(settings, c"bypass".as_ptr()) };

    let pitch_semitones =
        unsafe { obs_data_get_double(settings, c"pitch_semitones".as_ptr()) } as f32;
    let auto_pitch_enabled = unsafe { obs_data_get_bool(settings, c"auto_pitch_enabled".as_ptr()) };
    let auto_pitch_target_hz =
        unsafe { obs_data_get_double(settings, c"auto_pitch_target_hz".as_ptr()) } as f32;
    let index_ratio = unsafe { obs_data_get_double(settings, c"index_ratio".as_ptr()) } as f32;
    let protect = unsafe { obs_data_get_double(settings, c"protect".as_ptr()) } as f32;
    let rms_mix_rate = unsafe { obs_data_get_double(settings, c"rms_mix_rate".as_ptr()) } as f32;
    let response_threshold_db =
        unsafe { obs_data_get_double(settings, c"response_threshold_db".as_ptr()) } as f32;

    let engine_key = SubmittedEngineConfig {
        model_path: model_path.clone(),
        backend: if backend.is_empty() {
            "auto".to_owned()
        } else {
            backend.clone()
        },
        profile: if profile.is_empty() {
            "realtime_44960".to_owned()
        } else {
            profile.clone()
        },
        speaker_id,
        compute_margin_ms,
    };
    // Query current status before checking the config cache so a session in
    // Error state can retry the same configuration when the user updates settings.
    let mut pre_status = VfSessionStatus::default();
    let in_error = unsafe { (api.session_get_status)(instance.session, &mut pre_status) }
        == VfStatus::Ok
        && pre_status.state == crate::vf_abi::VfSessionState::Error as i32;

    let needs_configure = {
        let last = instance
            .last_engine_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        in_error || last.as_ref() != Some(&engine_key)
    };
    let conversion = json!({
        "pitchSemitones": pitch_semitones,
        "autoPitch": {"enabled": auto_pitch_enabled, "targetHz": auto_pitch_target_hz},
        "indexRatio": index_ratio,
        "protect": protect,
        "rmsMixRate": rms_mix_rate,
        "responseThresholdDb": response_threshold_db,
    });
    if !needs_configure {
        // For live-only edits prefer the ABI 1.2
        // JSON control setter (supports `responseThresholdDb`), falling back to
        // the ABI 1.1 struct setter on older core DLLs. If the loaded model has no
        // retrieval index, retry with `index_ratio = 0` so unrelated edits still
        // apply cleanly.
        let controls_rc = if let Some(set_controls_json) = core.session_set_controls_json {
            let send_json = |ratio: f32| -> VfStatus {
                let mut payload = conversion.clone();
                payload["indexRatio"] = json!(ratio);
                payload["bypass"] = json!(bypass);
                match CString::new(payload.to_string()) {
                    Ok(c_json) => unsafe { set_controls_json(instance.session, c_json.as_ptr()) },
                    Err(_) => VfStatus::InvalidArg,
                }
            };
            let mut rc = send_json(index_ratio);
            if rc == VfStatus::InvalidArg && index_ratio > 0.0 {
                rc = send_json(0.0);
                if rc == VfStatus::Ok {
                    obs_log(
                        LOG_WARNING,
                        "loaded model has no retrieval index; clamped index_ratio to 0 while applying live controls",
                    );
                }
            }
            rc
        } else {
            if response_threshold_db > DEFAULT_RESPONSE_THRESHOLD_DB as f32 {
                obs_log(
                    LOG_WARNING,
                    "Input Silence Gate requires vocal_fast_core.dll ABI 1.2+; ignoring response_threshold_db on ABI 1.1 runtime",
                );
            }
            let mut controls = VfConversionControls {
                pitch_semitones,
                auto_pitch_enabled: u8::from(auto_pitch_enabled),
                _pad0: [0; 3],
                auto_pitch_target_hz,
                index_ratio,
                protect,
                rms_mix_rate,
                bypass: u8::from(bypass),
                _pad1: [0; 3],
            };
            let mut rc = unsafe { (api.session_set_controls)(instance.session, &controls) };
            if rc == VfStatus::InvalidArg && controls.index_ratio > 0.0 {
                controls.index_ratio = 0.0;
                rc = unsafe { (api.session_set_controls)(instance.session, &controls) };
                if rc == VfStatus::Ok {
                    obs_log(
                        LOG_WARNING,
                        "loaded model has no retrieval index; clamped index_ratio to 0 while applying live controls",
                    );
                }
            }
            rc
        };
        if controls_rc != VfStatus::Ok {
            obs_log(
                LOG_WARNING,
                &format!("rejected live conversion controls update (status={controls_rc:?})"),
            );
        }

        return;
    }
    // Preserve the requested ratio for the new engine. The core applies
    // safe live controls to the outgoing engine while the switch is pending.
    // If OBS's raw backend/profile string changed (e.g. "auto" -> explicit
    // backend or profile alias) while targeting the same active indexless
    // engine, the core rejects `indexRatio > 0`; retry once with `0.0` so
    // `last_engine_config` converges and subsequent live controls (including
    // bypass and pitch) are never locked out.
    let payload = json!({
        "conversion": conversion,
        "modelPath": if engine_key.model_path.is_empty() { serde_json::Value::Null } else { json!(engine_key.model_path) },
        "backend": engine_key.backend,
        "profile": engine_key.profile,
        "speakerId": engine_key.speaker_id,
        "sampleRate": instance.sample_rate,
        "channels": instance.channels,
        "computeMarginMs": engine_key.compute_margin_ms,
        "bypass": bypass,
    });
    let (rc, clamped) = submit_configure_with_index_fallback(&payload, index_ratio, |raw| {
        match CString::new(raw) {
            Ok(c_json) => unsafe {
                (api.session_configure_async)(instance.session, c_json.as_ptr())
            },
            Err(_) => VfStatus::InvalidArg,
        }
    });
    if clamped {
        obs_log(
            LOG_WARNING,
            "loaded model has no retrieval index; clamped index_ratio to 0 while updating engine configuration",
        );
    }
    if rc == VfStatus::Ok {
        let mut last = instance
            .last_engine_config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *last = Some(engine_key);
        if let Some(watcher) = instance.status_watcher.as_ref() {
            watcher.notify_loading(pre_status.state);
        }
    } else {
        obs_log(
            LOG_WARNING,
            &format!("rejected engine configuration update (status={rc:?})"),
        );
    }
}

/// Real-time OBS audio callback. Zero heap allocations, zero locks, wrapped in
/// `catch_unwind` so a fault can never crash `obs64.exe`.
unsafe extern "C" fn filter_audio(
    data: *mut c_void,
    audio: *mut ObsAudioData,
) -> *mut ObsAudioData {
    std::panic::catch_unwind(|| unsafe {
        if data.is_null() || audio.is_null() {
            return audio;
        }
        let instance = &*(data.cast::<FilterInstance>());
        let Some(core) = instance.core.as_ref() else {
            return audio;
        };
        let api = core.api;
        if instance.session.is_null() {
            return audio;
        }
        let audio_ref = &mut *audio;
        let frames = audio_ref.frames;
        if frames == 0 {
            return audio;
        }

        let mut planes: [*mut f32; MAX_AV_PLANES] = [ptr::null_mut(); MAX_AV_PLANES];
        let mut active_channels: u32 = 0;
        for (dst, src) in planes.iter_mut().zip(audio_ref.data.iter()) {
            if src.is_null() {
                break;
            }
            *dst = (*src).cast::<f32>();
            active_channels += 1;
        }
        if active_channels == 0 {
            return audio;
        }

        let mut report = VfProcessReport::default();
        let rc = (api.session_process_planar)(
            instance.session,
            planes.as_ptr(),
            active_channels,
            frames,
            &mut report,
        );
        if rc == VfStatus::Ok
            && report.passthrough == 0
            && instance.compensate_timestamp.load(Ordering::Acquire)
        {
            let shift_ns = u64::from(report.latency_100us) * 100_000;
            if shift_ns > 0 {
                audio_ref.timestamp = audio_ref.timestamp.saturating_sub(shift_ns);
            }
        }
        audio
    })
    .unwrap_or(audio)
}

fn format_status_banner_for_token(token_ptr: *mut c_void) -> String {
    if token_ptr.is_null() || token_ptr as usize == UNAVAILABLE_TOKEN {
        return with_core(|res| match res {
            Ok(_) => "Ready: select a voice model to begin.".to_owned(),
            Err(err) => format!("Runtime unavailable: {err}"),
        });
    }
    let Some(view) = lookup_live_view(token_ptr) else {
        return "Session closed.".to_owned();
    };
    let guard = view.session.lock().unwrap_or_else(|e| e.into_inner());
    let Some(session_addr) = *guard else {
        return "Session closed.".to_owned();
    };
    let api = view.core.api;
    let session_ptr = session_addr as *mut VfSession;

    let mut json_ptr: *mut c_char = ptr::null_mut();
    let rc = unsafe { (api.session_get_status_json)(session_ptr, &mut json_ptr) };
    drop(guard);
    if rc != VfStatus::Ok || json_ptr.is_null() {
        return "Status unavailable.".to_owned();
    }
    let raw = unsafe { CStr::from_ptr(json_ptr) }
        .to_string_lossy()
        .into_owned();
    unsafe { (api.string_free)(json_ptr) };

    let Ok(parsed) = serde_json::from_str::<StatusJsonLite>(&raw) else {
        return raw;
    };
    let mut lines = Vec::new();
    match parsed.state.as_str() {
        "running" => {
            let lat = parsed.nominal_latency_ms.round() as i64;
            lines.push(format!(
                "Running · Latency ~{lat} ms · Compute {:.1} ms ({:.0}% load)",
                parsed.processing_ms, parsed.processing_load_percent
            ));
            if parsed.underflow_ms_per_second >= 0.5 {
                lines.push(format!(
                    "Underflow {:.1} ms/s (increase Compute Buffer Margin or lower GPU load)",
                    parsed.underflow_ms_per_second
                ));
            } else {
                lines.push("Underflow 0 ms/s".to_owned());
            }
            lines.push(format!(
                "A/V sync tip: add +{lat} ms Render Delay on webcam, or -{lat} ms Sync Offset on this mic."
            ));
            if !parsed.supports_retrieval {
                lines.push("Retrieval index: unavailable (index ratio locked to 0).".to_owned());
            }
        }
        "loading" => lines.push("Loading voice model / preparing inference engine...".to_owned()),
        "bypassed" => lines.push("Bypassed · passing original audio through.".to_owned()),
        "error" => {
            let err = parsed.last_error.as_deref().unwrap_or("unknown error");
            lines.push(format!("Error (passthrough active): {err}"));
        }
        _ => lines.push("Idle · select a voice model to start.".to_owned()),
    }
    if parsed.dll_conflict_detected {
        lines.push(
            "Warning: another OBS plugin preloaded a different DirectML/TensorRT DLL version."
                .to_owned(),
        );
    }
    lines.join(" | ")
}

fn list_library_models() -> Vec<(String, String)> {
    with_core(|res| {
        let Ok((api, core)) = res else {
            return Vec::new();
        };
        let mut json_ptr: *mut c_char = ptr::null_mut();
        let rc = unsafe { (api.core_list_models_json)(core, ptr::null(), &mut json_ptr) };
        if rc != VfStatus::Ok || json_ptr.is_null() {
            return Vec::new();
        }
        let raw = unsafe { CStr::from_ptr(json_ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { (api.string_free)(json_ptr) };
        let Ok(catalog) = serde_json::from_str::<ModelCatalogLite>(&raw) else {
            return Vec::new();
        };
        catalog
            .entries
            .into_iter()
            .filter(|entry| entry.components.synth.present)
            .map(|entry| {
                let label = if entry.display_name.trim().is_empty() {
                    entry.path.clone()
                } else {
                    entry.display_name
                };
                (label, entry.path)
            })
            .collect()
    })
}

fn list_backend_availability() -> Vec<BackendEntryLite> {
    with_core(|res| {
        let Ok((api, core)) = res else {
            return Vec::new();
        };
        let mut json_ptr: *mut c_char = ptr::null_mut();
        let rc = unsafe { (api.core_list_backends_json)(core, &mut json_ptr) };
        if rc != VfStatus::Ok || json_ptr.is_null() {
            return Vec::new();
        }
        let raw = unsafe { CStr::from_ptr(json_ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { (api.string_free)(json_ptr) };
        serde_json::from_str::<BackendCatalogLite>(&raw)
            .map(|catalog| catalog.backends)
            .unwrap_or_default()
    })
}
