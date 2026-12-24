//! OBS Studio audio filter implementation (`vocal_fast_voice_changer`).
//!
//! All callbacks catch Rust panics before crossing `extern "C"`, and
//! `filter_audio` performs zero heap allocations and takes zero locks.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Deserialize;
use serde_json::json;

use crate::core_loader::{LoadedCore, acquire_core, with_core};
use crate::obs_ffi::{
    LOG_WARNING, MAX_AV_PLANES, OBS_COMBO_FORMAT_STRING, OBS_COMBO_TYPE_LIST, OBS_PATH_FILE,
    OBS_SOURCE_AUDIO, OBS_SOURCE_TYPE_FILTER, OBS_TEXT_INFO, ObsAudioData, ObsSourceInfo,
    audio_output_get_channels, audio_output_get_sample_rate, module_text, obs_data_get_bool,
    obs_data_get_double, obs_data_get_int, obs_data_get_string, obs_data_set_default_bool,
    obs_data_set_default_double, obs_data_set_default_int, obs_data_set_default_string,
    obs_get_audio, obs_log, obs_properties_add_bool, obs_properties_add_float_slider,
    obs_properties_add_int, obs_properties_add_list, obs_properties_add_path,
    obs_properties_add_text, obs_properties_create, obs_property_list_add_string,
    obs_property_set_long_description, obs_register_source_s, read_cstr,
};
use crate::vf_abi::{VfConversionControls, VfProcessReport, VfSession, VfSessionStatus, VfStatus};

const MODEL_CUSTOM_SENTINEL: &str = "__custom__";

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
}

struct FilterInstance {
    // Field order: keep `core` alive until after `Drop` calls `session_destroy`
    // (OBS may invoke `obs_module_unload` before destroying lingering sources
    // during `obs_shutdown`).
    core: Option<Arc<LoadedCore>>,
    session: *mut VfSession,
    sample_rate: u32,
    channels: u16,
    compensate_timestamp: AtomicBool,
    last_engine_config: std::sync::Mutex<Option<SubmittedEngineConfig>>,
}

impl Drop for FilterInstance {
    fn drop(&mut self) {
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
            obs_data_set_default_bool(settings, c"bypass".as_ptr(), false);
            obs_data_set_default_double(settings, c"pitch_semitones".as_ptr(), 0.0);
            obs_data_set_default_bool(settings, c"auto_pitch_enabled".as_ptr(), true);
            obs_data_set_default_double(settings, c"auto_pitch_target_hz".as_ptr(), 255.0);
            obs_data_set_default_double(settings, c"index_ratio".as_ptr(), 0.0);
            obs_data_set_default_double(settings, c"protect".as_ptr(), 0.33);
            obs_data_set_default_double(settings, c"rms_mix_rate".as_ptr(), 1.0);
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

    // Live status & A/V sync guidance banner.
    let status_text = format_status_banner(data);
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
        obs_properties_add_path(
            props,
            c"custom_model_path".as_ptr(),
            module_text(c"VocalFast.CustomModelPath", c"Custom Model File"),
            OBS_PATH_FILE,
            c"Voice Models (*.vfr *.vfrm *.json);;All Files (*.*)".as_ptr(),
            c"".as_ptr(),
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
        obs_property_list_add_string(
            profile_list,
            module_text(c"VocalFast.ProfileRealtime", c"Realtime (44960)"),
            c"realtime_44960".as_ptr(),
        );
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

        obs_properties_add_int(
            props,
            c"speaker_id".as_ptr(),
            module_text(c"VocalFast.SpeakerId", c"Speaker ID"),
            0,
            100,
            1,
        );
        obs_properties_add_bool(
            props,
            c"bypass".as_ptr(),
            module_text(c"VocalFast.Bypass", c"Bypass (Pass original audio)"),
        );
        obs_properties_add_float_slider(
            props,
            c"pitch_semitones".as_ptr(),
            module_text(c"VocalFast.Pitch", c"Pitch Shift (semitones)"),
            -24.0,
            24.0,
            0.1,
        );
        obs_properties_add_bool(
            props,
            c"auto_pitch_enabled".as_ptr(),
            module_text(c"VocalFast.AutoPitchEnabled", c"Automatic Pitch Matching"),
        );
        obs_properties_add_float_slider(
            props,
            c"auto_pitch_target_hz".as_ptr(),
            module_text(c"VocalFast.AutoPitchTarget", c"Target Pitch (Hz)"),
            50.0,
            1200.0,
            1.0,
        );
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
        obs_properties_add_float_slider(
            props,
            c"rms_mix_rate".as_ptr(),
            module_text(c"VocalFast.RmsMixRate", c"RMS Mix Rate"),
            0.0,
            1.0,
            0.01,
        );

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

unsafe extern "C" fn filter_create(settings: *mut c_void, _source: *mut c_void) -> *mut c_void {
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

        let instance = Box::new(FilterInstance {
            core,
            session,
            sample_rate,
            channels,
            compensate_timestamp: AtomicBool::new(false),
            last_engine_config: std::sync::Mutex::new(None),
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
    let speaker_id = unsafe { obs_data_get_int(settings, c"speaker_id".as_ptr()) } as i32;
    let bypass = unsafe { obs_data_get_bool(settings, c"bypass".as_ptr()) };

    let pitch_semitones =
        unsafe { obs_data_get_double(settings, c"pitch_semitones".as_ptr()) } as f32;
    let auto_pitch_enabled = unsafe { obs_data_get_bool(settings, c"auto_pitch_enabled".as_ptr()) };
    let auto_pitch_target_hz =
        unsafe { obs_data_get_double(settings, c"auto_pitch_target_hz".as_ptr()) } as f32;
    let index_ratio = unsafe { obs_data_get_double(settings, c"index_ratio".as_ptr()) } as f32;
    let protect = unsafe { obs_data_get_double(settings, c"protect".as_ptr()) } as f32;
    let rms_mix_rate = unsafe { obs_data_get_double(settings, c"rms_mix_rate".as_ptr()) } as f32;

    // Publish live conversion parameters lock-free first. If the loaded model
    // has no retrieval index, OBS settings may still hold a stale nonzero
    // `index_ratio` from a previous indexed voice; retry with `index_ratio = 0`
    // so unrelated edits (pitch, bypass, protect, RMS) still apply cleanly.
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
    let mut controls_rc = unsafe { (api.session_set_controls)(instance.session, &controls) };
    if controls_rc == VfStatus::InvalidArg && controls.index_ratio > 0.0 {
        controls.index_ratio = 0.0;
        controls_rc = unsafe { (api.session_set_controls)(instance.session, &controls) };
        if controls_rc == VfStatus::Ok {
            obs_log(
                LOG_WARNING,
                "loaded model has no retrieval index; clamped index_ratio to 0 while applying live controls",
            );
        }
    }
    if controls_rc != VfStatus::Ok {
        obs_log(
            LOG_WARNING,
            &format!("rejected live conversion controls update (status={controls_rc:?})"),
        );
    }

    // Only submit `session_configure_async` when an engine-affecting field
    // changed; dragging pitch/index/protect/RMS sliders or toggling bypass
    // already took effect lock-free via `session_set_controls` above.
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
    if needs_configure {
        let payload = json!({
            "modelPath": if engine_key.model_path.is_empty() { serde_json::Value::Null } else { json!(engine_key.model_path) },
            "backend": engine_key.backend,
            "profile": engine_key.profile,
            "speakerId": engine_key.speaker_id,
            "sampleRate": instance.sample_rate,
            "channels": instance.channels,
            "computeMarginMs": 10,
            "bypass": bypass,
        });
        if let Ok(c_json) = CString::new(payload.to_string()) {
            let rc = unsafe { (api.session_configure_async)(instance.session, c_json.as_ptr()) };
            if rc == VfStatus::Ok {
                let mut last = instance
                    .last_engine_config
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *last = Some(engine_key);
            }
        }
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

fn format_status_banner(data: *mut c_void) -> String {
    if data.is_null() {
        return with_core(|res| match res {
            Ok(_) => "Ready: select a voice model to begin.".to_owned(),
            Err(err) => format!("Runtime unavailable: {err}"),
        });
    }
    let instance = unsafe { &*(data.cast::<FilterInstance>()) };
    let Some(core) = instance.core.as_ref() else {
        return with_core(|res| match res {
            Ok(_) => "Session not initialized.".to_owned(),
            Err(err) => format!("Runtime unavailable: {err}"),
        });
    };
    let api = core.api;
    if instance.session.is_null() {
        return "Session not initialized.".to_owned();
    }

    let mut json_ptr: *mut c_char = ptr::null_mut();
    let rc = unsafe { (api.session_get_status_json)(instance.session, &mut json_ptr) };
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
