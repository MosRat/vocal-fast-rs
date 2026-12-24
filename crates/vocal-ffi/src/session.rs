//! Per-instance voice-conversion session owned by `VfSession`.
//!
//! Architecture:
//! - Audio thread calls [`SessionInner::process_planar`] /
//!   [`SessionInner::process_interleaved`] without locks, heap allocations, or
//!   drops.
//! - Control/UI thread calls [`SessionInner::configure_async`],
//!   [`SessionInner::set_controls`], [`SessionInner::stop_async`], and
//!   [`SessionInner::status`].
//! - A dedicated coordinator thread handles blocking model loads, TensorRT
//!   pipeline preparation, `ProcessingSession` startup/teardown, periodic
//!   telemetry sampling, and deferred retirement of old [`HostPort`]s.

use std::cell::UnsafeCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use vocal_runtime::{
    PrepareTensorRtOptions, RuntimeBackend, RuntimeConfig, RuntimeContext,
    prepare_tensorrt_pipeline_cancellable,
};
use vocal_session::{
    BufferPolicy, HostPort, ProcessingSession, SessionControls, SessionSpec, WorkerThreadSetup,
};
use vocal_types::{AudioFormat, ConversionConfig, ModelDescriptor};

use crate::abi::{
    VF_MAX_CHANNELS, VfConversionControls, VfLogLevel, VfProcessReport, VfSessionState,
    VfSessionStatus, VfStatus,
};
use crate::core::CoreInner;

const RETIRE_SLOTS: usize = 8;
const TELEMETRY_POLL: Duration = Duration::from_millis(500);

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SessionConfigJson {
    #[serde(default)]
    pub model_path: Option<String>,
    /// `"auto"`, `"tensorRtRtx"`, `"directMl"`, `"rvcCpu"`, or `"passthrough"`.
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub speaker_id: Option<i32>,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_channels")]
    pub channels: u16,
    #[serde(default = "default_compute_margin_ms")]
    pub compute_margin_ms: u32,
    #[serde(default)]
    pub conversion: Option<ConversionConfig>,
    #[serde(default)]
    pub bypass: Option<bool>,
    #[serde(default)]
    pub directml_device_id: Option<String>,
    #[serde(default)]
    pub tensorrt_cache_dir: Option<String>,
    #[serde(default)]
    pub hubert_source: Option<String>,
    #[serde(default)]
    pub rmvpe_source: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub(crate) struct AutoPitchPatchJson {
    pub enabled: Option<bool>,
    pub target_hz: Option<f32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub(crate) struct LiveControlsJson {
    pub pitch_semitones: Option<f32>,
    pub auto_pitch: Option<AutoPitchPatchJson>,
    pub index_ratio: Option<f32>,
    pub protect: Option<f32>,
    pub rms_mix_rate: Option<f32>,
    pub response_threshold_db: Option<f32>,
    pub bypass: Option<bool>,
}

fn default_sample_rate() -> u32 {
    48_000
}

fn default_channels() -> u16 {
    2
}

fn default_compute_margin_ms() -> u32 {
    10
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActiveEngineKey {
    model_path: Option<String>,
    backend: RuntimeBackend,
    profile: String,
    speaker_id: i32,
    sample_rate: u32,
    channels: u16,
    compute_margin_ms: u32,
    directml_device_id: Option<String>,
    tensorrt_cache_dir: Option<String>,
    hubert_source: Option<String>,
    rmvpe_source: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SessionStatusJson {
    pub state: String,
    pub nominal_latency_frames: u32,
    pub nominal_latency_ms: f64,
    pub processing_ms: f64,
    pub processing_load_percent: f64,
    pub underflow_ms_per_second: f64,
    pub model_path: Option<String>,
    pub backend: Option<String>,
    pub last_error: Option<String>,
    pub dll_conflict_detected: bool,
    pub bypassed: bool,
    pub supports_retrieval: bool,
}

#[derive(Clone, Debug)]
struct SharedStatus {
    state: VfSessionState,
    nominal_latency_frames: u32,
    nominal_latency_ms: f64,
    processing_ms: f64,
    processing_load_percent: f64,
    underflow_ms_per_second: f64,
    model_path: Option<String>,
    backend: Option<String>,
    last_error: Option<String>,
    dll_conflict_detected: bool,
}

impl Default for SharedStatus {
    fn default() -> Self {
        Self {
            state: VfSessionState::Idle,
            nominal_latency_frames: 0,
            nominal_latency_ms: 0.0,
            processing_ms: 0.0,
            processing_load_percent: 0.0,
            underflow_ms_per_second: 0.0,
            model_path: None,
            backend: None,
            last_error: None,
            dll_conflict_detected: false,
        }
    }
}

enum PendingCommand {
    Configure {
        index_ratio_revision: u64,
        generation: u64,
        config: Box<SessionConfigJson>,
    },
    Stop {
        generation: u64,
    },
}

struct MailboxState {
    shutdown: bool,
    pending: Option<PendingCommand>,
    active_key: Option<ActiveEngineKey>,
    index_ratio_revision: u64,
}

/// Bounded single-slot coalescing mailbox between UI control threads and the
/// background coordinator thread. Rapid UI edits overwrite the pending command
/// instead of growing an unbounded channel.
struct CoordinatorMailbox {
    state: Mutex<MailboxState>,
    wake: Condvar,
}

impl CoordinatorMailbox {
    fn new() -> Self {
        Self {
            state: Mutex::new(MailboxState {
                shutdown: false,
                pending: None,
                active_key: None,
                index_ratio_revision: 0,
            }),
            wake: Condvar::new(),
        }
    }

    fn send(
        &self,
        handoff: &SharedHandoff,
        config: Option<Box<SessionConfigJson>>,
    ) -> Result<(), String> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.shutdown {
            return Err("session coordinator is shut down".into());
        }
        // Control writers must agree on one order for live edits, cancellation
        // generations and the single pending slot. Audio readers never take this lock.
        if let Some(config) = &config {
            if let Some(conversion) = config.conversion {
                vocal_engine::validate_conversion(conversion).map_err(|e| e.to_string())?;
                if conversion.index_ratio > 0.0
                    && !handoff.supports_retrieval.load(Ordering::Acquire)
                {
                    if same_active_engine(&guard.active_key, config) {
                        return Err(
                            "loaded model has no retrieval index; index_ratio must remain 0".into(),
                        );
                    }
                    // Keep the currently running indexless worker safe until the
                    // replacement model finishes loading and publishes its capability.
                    let mut safe_live = conversion;
                    safe_live.index_ratio = 0.0;
                    handoff.controls.set(safe_live).map_err(|e| e.to_string())?;
                } else {
                    handoff
                        .controls
                        .set(conversion)
                        .map_err(|e| e.to_string())?;
                }
                guard.index_ratio_revision = guard.index_ratio_revision.wrapping_add(1);
            }
            if let Some(bypass) = config.bypass {
                handoff.controls.set_bypass(bypass);
            }
        }
        let generation = handoff
            .latest_generation
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        guard.pending = Some(match config {
            Some(config) => PendingCommand::Configure {
                generation,
                config,
                index_ratio_revision: guard.index_ratio_revision,
            },
            None => PendingCommand::Stop { generation },
        });
        drop(guard);
        self.wake.notify_one();
        Ok(())
    }

    fn reset_active_engine(&self, handoff: &SharedHandoff) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.active_key = None;
        handoff.supports_retrieval.store(true, Ordering::Release);
    }

    fn shutdown(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.shutdown = true;
        guard.pending = None;
        drop(guard);
        self.wake.notify_one();
    }

    fn is_shutdown(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .shutdown
    }

    fn take_or_wait(&self, timeout: Option<Duration>) -> Option<Option<PendingCommand>> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.shutdown {
            return None;
        }
        if let Some(cmd) = guard.pending.take() {
            return Some(Some(cmd));
        }
        match timeout {
            None => {
                guard = self
                    .wake
                    .wait_while(guard, |state| !state.shutdown && state.pending.is_none())
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            Some(dur) if !dur.is_zero() => {
                let (next_guard, _) = self
                    .wake
                    .wait_timeout(guard, dur)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard = next_guard;
            }
            Some(_) => {}
        }
        if guard.shutdown {
            return None;
        }
        Some(guard.pending.take())
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);
struct AudioGuard<'a>(&'a AtomicBool);
impl Drop for AudioGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
impl AudioThreadHandoff {
    fn enter(&self) -> Result<AudioGuard<'_>, VfStatus> {
        let flag = &self.audio_in_flight.0;
        flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| VfStatus::InvalidState)?;
        Ok(AudioGuard(flag))
    }
}
#[repr(align(64))]
struct AudioThreadHandoff {
    audio_in_flight: CachePadded<AtomicBool>,
    pending_port: AtomicPtr<HostPort>,
    clear_port: AtomicBool,
}

struct SharedHandoff {
    /// Isolated on its own cache line so real-time audio callbacks checking
    /// handoff state never false-share with `status` mutex locks or telemetry.
    audio: AudioThreadHandoff,
    retire_ports: [AtomicPtr<HostPort>; RETIRE_SLOTS],
    controls: SessionControls,
    supports_retrieval: AtomicBool,
    status: Mutex<SharedStatus>,
    latest_generation: AtomicU64,
}

impl SharedHandoff {
    fn new(controls: SessionControls) -> Self {
        Self {
            audio: AudioThreadHandoff {
                audio_in_flight: CachePadded(AtomicBool::new(false)),
                pending_port: AtomicPtr::new(std::ptr::null_mut()),
                clear_port: AtomicBool::new(false),
            },
            retire_ports: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())),
            controls,
            supports_retrieval: AtomicBool::new(true),
            status: Mutex::new(SharedStatus::default()),
            latest_generation: AtomicU64::new(0),
        }
    }

    /// Coordinator publishes a newly built [`HostPort`] for the audio thread.
    fn publish_port(&self, port: HostPort) {
        self.reclaim_retired();
        self.audio.clear_port.store(false, Ordering::Release);
        let raw = Box::into_raw(Box::new(port));
        let previous = self.audio.pending_port.swap(raw, Ordering::AcqRel);
        if !previous.is_null() {
            // Audio thread never picked up the prior pending port; free it here.
            unsafe { drop(Box::from_raw(previous)) };
        }
    }

    /// Coordinator requests the audio thread to release its active port.
    fn request_clear_port(&self) {
        self.reclaim_retired();
        let unconsumed = self
            .audio
            .pending_port
            .swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !unconsumed.is_null() {
            unsafe { drop(Box::from_raw(unconsumed)) };
        }
        self.audio.clear_port.store(true, Ordering::Release);
    }

    /// Audio thread hands an old port back to the coordinator for deallocation.
    fn enqueue_retire(&self, old: Box<HostPort>) {
        let raw = Box::into_raw(old);
        for slot in &self.retire_ports {
            if slot
                .compare_exchange(
                    std::ptr::null_mut(),
                    raw,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return;
            }
        }
        // Fallback if all 8 retire slots were somehow full simultaneously.
        unsafe { drop(Box::from_raw(raw)) };
    }

    /// Coordinator frees any ports returned by the audio thread.
    fn reclaim_retired(&self) {
        for slot in &self.retire_ports {
            let ptr = slot.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !ptr.is_null() {
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }
}

impl Drop for SharedHandoff {
    fn drop(&mut self) {
        let pending = self
            .audio
            .pending_port
            .swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !pending.is_null() {
            unsafe { drop(Box::from_raw(pending)) };
        }
        self.reclaim_retired();
    }
}

pub(crate) struct SessionInner {
    handoff: Arc<SharedHandoff>,
    /// Owned exclusively by the serialized host audio callback thread (and
    /// dropped in `Drop` after the host stops invoking audio callbacks).
    audio_port: UnsafeCell<Option<Box<HostPort>>>,
    mailbox: Arc<CoordinatorMailbox>,
    coordinator: Option<JoinHandle<()>>,
}

// SAFETY: the acquire/release audio guard serializes all access to audio_port.
// Drop has exclusive access after callbacks cease.
unsafe impl Send for SessionInner {}
unsafe impl Sync for SessionInner {}

impl SessionInner {
    pub fn new(core: Arc<CoreInner>) -> Result<Self, String> {
        let controls = SessionControls::default();
        let handoff = Arc::new(SharedHandoff::new(controls));
        let worker_handoff = Arc::clone(&handoff);
        let mailbox = Arc::new(CoordinatorMailbox::new());
        let worker_mailbox = Arc::clone(&mailbox);

        let coordinator = thread::Builder::new()
            .name("vocal-ffi-coordinator".into())
            .spawn(move || {
                let logger = core.logger.clone();
                logger.with_scoped_tracing(|| {
                    coordinator_loop(core, worker_handoff, worker_mailbox);
                });
            })
            .map_err(|e| format!("failed to spawn session coordinator thread: {e}"))?;

        Ok(Self {
            handoff,
            audio_port: UnsafeCell::new(None),
            mailbox,
            coordinator: Some(coordinator),
        })
    }

    pub fn configure_async(&self, config: SessionConfigJson) -> Result<(), String> {
        self.mailbox.send(&self.handoff, Some(Box::new(config)))
    }

    pub fn set_controls(&self, raw: VfConversionControls) -> Result<(), String> {
        let mut writer = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        let current = self.handoff.controls.get();
        let conversion = ConversionConfig {
            pitch_semitones: raw.pitch_semitones,
            auto_pitch: vocal_types::AutoPitchConfig {
                enabled: raw.auto_pitch_enabled != 0,
                target_hz: raw.auto_pitch_target_hz,
            },
            index_ratio: raw.index_ratio,
            protect: raw.protect,
            rms_mix_rate: raw.rms_mix_rate,
            response_threshold_db: current.response_threshold_db,
        };
        if conversion.index_ratio > 0.0 && !self.handoff.supports_retrieval.load(Ordering::Acquire)
        {
            return Err("loaded model has no retrieval index; index_ratio must remain 0".into());
        }
        self.handoff
            .controls
            .set(conversion)
            .map_err(|e| e.to_string())?;
        self.handoff.controls.set_bypass(raw.bypass != 0);
        writer.index_ratio_revision = writer.index_ratio_revision.wrapping_add(1);
        Ok(())
    }

    pub fn set_controls_json(&self, patch: LiveControlsJson) -> Result<(), String> {
        let mut writer = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut conversion = self.handoff.controls.get();
        if let Some(v) = patch.pitch_semitones {
            conversion.pitch_semitones = v;
        }
        if let Some(auto_pitch) = patch.auto_pitch {
            if let Some(enabled) = auto_pitch.enabled {
                conversion.auto_pitch.enabled = enabled;
            }
            if let Some(target_hz) = auto_pitch.target_hz {
                conversion.auto_pitch.target_hz = target_hz;
            }
        }
        if let Some(v) = patch.index_ratio {
            conversion.index_ratio = v;
        }
        if let Some(v) = patch.protect {
            conversion.protect = v;
        }
        if let Some(v) = patch.rms_mix_rate {
            conversion.rms_mix_rate = v;
        }
        if let Some(v) = patch.response_threshold_db {
            conversion.response_threshold_db = v;
        }
        if conversion.index_ratio > 0.0 && !self.handoff.supports_retrieval.load(Ordering::Acquire)
        {
            return Err("loaded model has no retrieval index; index_ratio must remain 0".into());
        }
        self.handoff
            .controls
            .set(conversion)
            .map_err(|e| e.to_string())?;
        if let Some(bypass) = patch.bypass {
            self.handoff.controls.set_bypass(bypass);
        }
        if patch.index_ratio.is_some() {
            writer.index_ratio_revision = writer.index_ratio_revision.wrapping_add(1);
        }
        Ok(())
    }

    pub fn stop_async(&self) -> Result<(), String> {
        self.mailbox.send(&self.handoff, None)
    }

    pub fn recalibrate_pitch(&self) {
        self.handoff.controls.request_pitch_recalibration();
    }

    /// Real-time planar audio callback. Zero locks, zero heap allocations (even
    /// on error paths), no heap deallocation.
    pub unsafe fn process_planar(
        &self,
        planes: *const *mut f32,
        channels: u32,
        frames: u32,
    ) -> Result<VfProcessReport, VfStatus> {
        let channels = channels as usize;
        let frames = frames as usize;
        if channels == 0 || channels > VF_MAX_CHANNELS {
            return Err(VfStatus::InvalidArg);
        }
        if frames == 0 {
            return Ok(VfProcessReport::default());
        }
        if planes.is_null() {
            return Err(VfStatus::InvalidArg);
        }
        let _guard = self.handoff.audio.enter()?;
        let port_slot = unsafe { &mut *self.audio_port.get() };
        self.poll_port_handoff(port_slot);
        let Some(port) = port_slot.as_deref_mut() else {
            return Ok(VfProcessReport {
                frames_processed: frames as u32,
                passthrough: 1,
                ..VfProcessReport::default()
            });
        };
        if usize::from(port.format().channels) != channels {
            return Ok(VfProcessReport {
                frames_processed: frames as u32,
                passthrough: 1,
                ..VfProcessReport::default()
            });
        }

        // Build stack-allocated slice array with zero heap allocations.
        let mut stack_slices: [&mut [f32]; VF_MAX_CHANNELS] = std::array::from_fn(|_| &mut [][..]);
        for (idx, slice_slot) in stack_slices.iter_mut().take(channels).enumerate() {
            let ptr = unsafe { *planes.add(idx) };
            if ptr.is_null() {
                return Err(VfStatus::InvalidArg);
            }
            *slice_slot = unsafe { std::slice::from_raw_parts_mut(ptr, frames) };
        }
        let report = port
            .process_planar(&mut stack_slices[..channels], frames)
            .map_err(|_| VfStatus::InvalidArg)?;
        Ok(VfProcessReport {
            frames_processed: report.frames_processed.min(u32::MAX as usize) as u32,
            underflow_samples: report.underflow_samples.min(u32::MAX as usize) as u32,
            input_overflows: report.input_overflows.min(u32::MAX as usize) as u32,
            passthrough: u8::from(report.passthrough),
            priming: u8::from(report.priming),
            latency_100us: (port.nominal_latency_ms() * 10.0).round() as u16,
        })
    }

    /// Real-time interleaved audio callback. Zero locks, zero heap allocations
    /// (even on error paths), no heap deallocation.
    pub unsafe fn process_interleaved(
        &self,
        samples: *mut f32,
        channels: u32,
        frames: u32,
    ) -> Result<VfProcessReport, VfStatus> {
        let channels = channels as usize;
        let frames = frames as usize;
        if channels == 0 || channels > VF_MAX_CHANNELS {
            return Err(VfStatus::InvalidArg);
        }
        if frames == 0 {
            return Ok(VfProcessReport::default());
        }
        if samples.is_null() {
            return Err(VfStatus::InvalidArg);
        }
        let Some(total_samples) = frames.checked_mul(channels) else {
            return Err(VfStatus::InvalidArg);
        };
        let _guard = self.handoff.audio.enter()?;
        let port_slot = unsafe { &mut *self.audio_port.get() };
        self.poll_port_handoff(port_slot);
        let Some(port) = port_slot.as_deref_mut() else {
            return Ok(VfProcessReport {
                frames_processed: frames as u32,
                passthrough: 1,
                ..VfProcessReport::default()
            });
        };
        if usize::from(port.format().channels) != channels {
            return Ok(VfProcessReport {
                frames_processed: frames as u32,
                passthrough: 1,
                ..VfProcessReport::default()
            });
        }
        let slice = unsafe { std::slice::from_raw_parts_mut(samples, total_samples) };
        let report = port
            .process_interleaved(slice)
            .map_err(|_| VfStatus::InvalidArg)?;
        Ok(VfProcessReport {
            frames_processed: report.frames_processed.min(u32::MAX as usize) as u32,
            underflow_samples: report.underflow_samples.min(u32::MAX as usize) as u32,
            input_overflows: report.input_overflows.min(u32::MAX as usize) as u32,
            passthrough: u8::from(report.passthrough),
            priming: u8::from(report.priming),
            latency_100us: (port.nominal_latency_ms() * 10.0).round() as u16,
        })
    }

    fn poll_port_handoff(&self, current: &mut Option<Box<HostPort>>) {
        // Guard atomic swaps with read-only Acquire loads so steady-state
        // callbacks perform zero atomic writes (`LOCK XCHG`).
        if !self
            .handoff
            .audio
            .pending_port
            .load(Ordering::Acquire)
            .is_null()
        {
            let pending = self
                .handoff
                .audio
                .pending_port
                .swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !pending.is_null() {
                let next = unsafe { Box::from_raw(pending) };
                if let Some(old) = current.replace(next) {
                    self.handoff.enqueue_retire(old);
                }
                return;
            }
        }
        if self.handoff.audio.clear_port.load(Ordering::Acquire)
            && self.handoff.audio.clear_port.swap(false, Ordering::AcqRel)
            && let Some(old) = current.take()
        {
            self.handoff.enqueue_retire(old);
        }
    }

    pub fn status(&self) -> VfSessionStatus {
        let bypassed = self.handoff.controls.is_bypassed();
        let guard = self
            .handoff
            .status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let state = if bypassed && guard.state == VfSessionState::Running {
            VfSessionState::Bypassed
        } else {
            guard.state
        };
        VfSessionStatus {
            state: state as i32,
            nominal_latency_frames: guard.nominal_latency_frames,
            nominal_latency_ms: guard.nominal_latency_ms,
            processing_ms: guard.processing_ms,
            processing_load_percent: guard.processing_load_percent,
            underflow_ms_per_second: guard.underflow_ms_per_second,
            has_error: u8::from(guard.last_error.is_some()),
            dll_conflict_detected: u8::from(guard.dll_conflict_detected),
            _pad: [0; 6],
        }
    }

    pub fn status_json(&self) -> Result<String, String> {
        let bypassed = self.handoff.controls.is_bypassed();
        let payload = {
            let guard = self
                .handoff
                .status
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let effective = if bypassed && guard.state == VfSessionState::Running {
                VfSessionState::Bypassed
            } else {
                guard.state
            };
            let state_label = match effective {
                VfSessionState::Idle => "idle",
                VfSessionState::Loading => "loading",
                VfSessionState::Running => "running",
                VfSessionState::Bypassed => "bypassed",
                VfSessionState::Error => "error",
            };
            SessionStatusJson {
                state: state_label.to_owned(),
                nominal_latency_frames: guard.nominal_latency_frames,
                nominal_latency_ms: guard.nominal_latency_ms,
                processing_ms: guard.processing_ms,
                processing_load_percent: guard.processing_load_percent,
                underflow_ms_per_second: guard.underflow_ms_per_second,
                model_path: guard.model_path.clone(),
                backend: guard.backend.clone(),
                last_error: guard.last_error.clone(),
                dll_conflict_detected: guard.dll_conflict_detected,
                bypassed,
                supports_retrieval: self.handoff.supports_retrieval.load(Ordering::Acquire),
            }
        };
        serde_json::to_string(&payload).map_err(|e| e.to_string())
    }
}

impl Drop for SessionInner {
    fn drop(&mut self) {
        self.mailbox.shutdown();
        if let Some(join) = self.coordinator.take()
            && join.thread().id() != thread::current().id()
        {
            let _ = join.join();
        }
        // Audio callbacks have stopped before destroy; release any remaining
        // port held by the audio slot.
        let _ = unsafe { (*self.audio_port.get()).take() };
    }
}

struct ActiveRuntime {
    key: ActiveEngineKey,
    runtime: RuntimeContext,
    session: ProcessingSession,
}

impl ActiveRuntime {
    fn stop(mut self) {
        let _ = self.runtime.stop_processing();
        self.session.stop();
    }
}

fn coordinator_loop(
    core: Arc<CoreInner>,
    handoff: Arc<SharedHandoff>,
    mailbox: Arc<CoordinatorMailbox>,
) {
    let mut active: Option<ActiveRuntime> = None;
    let mut next_telemetry = Instant::now() + TELEMETRY_POLL;

    loop {
        handoff.reclaim_retired();
        let wait = if active.is_some() {
            let now = Instant::now();
            if now >= next_telemetry {
                poll_active_telemetry(&handoff, &mailbox, &mut active);
                next_telemetry = Instant::now() + TELEMETRY_POLL;
            }
            if active.is_some() {
                Some(next_telemetry.saturating_duration_since(Instant::now()))
            } else {
                None
            }
        } else {
            // Park indefinitely while idle/error instead of waking on a timer.
            None
        };
        match mailbox.take_or_wait(wait) {
            None => {
                mailbox.reset_active_engine(&handoff);
                handoff.request_clear_port();
                if let Some(running) = active.take() {
                    running.stop();
                }
                handoff.reclaim_retired();
                break;
            }
            Some(Some(PendingCommand::Stop { generation })) => {
                if generation != handoff.latest_generation.load(Ordering::Acquire) {
                    continue;
                }
                mailbox.reset_active_engine(&handoff);
                handoff.request_clear_port();
                if let Some(running) = active.take() {
                    running.stop();
                }
                update_status(&handoff, |s| {
                    s.state = VfSessionState::Idle;
                    s.nominal_latency_frames = 0;
                    s.nominal_latency_ms = 0.0;
                    s.processing_ms = 0.0;
                    s.processing_load_percent = 0.0;
                    s.underflow_ms_per_second = 0.0;
                    s.last_error = None;
                });
            }
            Some(Some(PendingCommand::Configure {
                generation,
                config,
                index_ratio_revision,
            })) => {
                if generation != handoff.latest_generation.load(Ordering::Acquire) {
                    continue;
                }
                handle_configure(
                    &core,
                    &handoff,
                    &mailbox,
                    generation,
                    index_ratio_revision,
                    &mut active,
                    *config,
                );
                next_telemetry = Instant::now() + TELEMETRY_POLL;
            }
            Some(None) => {}
        }
    }
}

fn handle_configure(
    core: &CoreInner,
    handoff: &Arc<SharedHandoff>,
    mailbox: &Arc<CoordinatorMailbox>,
    generation: u64,
    enqueued_index_ratio_revision: u64,
    active: &mut Option<ActiveRuntime>,
    config: SessionConfigJson,
) {
    let backend = match resolve_backend(config.backend.as_deref()) {
        Ok(backend) => backend,
        Err(message) => {
            mailbox.reset_active_engine(handoff);
            handoff.request_clear_port();
            if let Some(running) = active.take() {
                running.stop();
            }
            core.logger.log(VfLogLevel::Error, &message);
            set_error_status(handoff, message);
            return;
        }
    };
    let normalized_model = config
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(ToOwned::to_owned);

    // Selecting no model with a non-passthrough backend moves cleanly to Idle.
    if normalized_model.is_none() && backend != RuntimeBackend::Passthrough {
        mailbox.reset_active_engine(handoff);
        handoff.request_clear_port();
        if let Some(running) = active.take() {
            running.stop();
        }
        update_status(handoff, |s| {
            s.state = VfSessionState::Idle;
            s.model_path = None;
            s.backend = Some(backend_name(backend).into());
            s.nominal_latency_frames = 0;
            s.nominal_latency_ms = 0.0;
            s.last_error = None;
        });
        return;
    }

    let profile = canonical_profile(config.profile.as_deref()).to_owned();
    let speaker_id = config.speaker_id.unwrap_or(0);
    let key = ActiveEngineKey {
        model_path: normalized_model.clone(),
        backend,
        profile: profile.clone(),
        speaker_id,
        sample_rate: config.sample_rate,
        channels: config.channels,
        compute_margin_ms: config.compute_margin_ms,
        directml_device_id: config.directml_device_id.clone(),
        tensorrt_cache_dir: config.tensorrt_cache_dir.clone(),
        hubert_source: config.hubert_source.clone(),
        rmvpe_source: config.rmvpe_source.clone(),
    };

    // If engine/model/format didn't change and worker is still alive, live
    // controls were already updated lock-free — avoid restarting the stream!
    if let Some(running) = active.as_ref()
        && running.key == key
        && running.session.is_alive()
    {
        return;
    }

    update_status(handoff, |s| {
        s.state = VfSessionState::Loading;
        s.model_path = normalized_model.clone();
        s.backend = Some(backend_name(backend).into());
        s.nominal_latency_frames = 0;
        s.nominal_latency_ms = 0.0;
        s.last_error = None;
    });

    // Tear down any previous active GPU/CPU engine BEFORE allocating the
    // replacement so two full TensorRT/DirectML engines never coexist in VRAM
    // simultaneously on 6-8 GB GPUs.
    if active.is_some() {
        mailbox.reset_active_engine(handoff);
        handoff.request_clear_port();
        if let Some(previous) = active.take() {
            previous.stop();
        }
        handoff.reclaim_retired();
    }

    let cancelled =
        || mailbox.is_shutdown() || generation != handoff.latest_generation.load(Ordering::Acquire);
    if cancelled() {
        return;
    }

    match build_active_runtime(
        core,
        handoff,
        mailbox,
        generation,
        &config,
        key,
        enqueued_index_ratio_revision,
        &cancelled,
    ) {
        Ok(Some((new_active, port))) => {
            if cancelled() {
                drop(port);
                new_active.stop();
                mailbox.reset_active_engine(handoff);
                return;
            }
            let nominal_frames = port.nominal_latency_frames().min(u32::MAX as usize) as u32;
            let nominal_ms = port.nominal_latency_ms();
            let dll_conflict = core.check_runtime_dlls().any_conflict;
            handoff.publish_port(port);
            *active = Some(new_active);
            update_status(handoff, |s| {
                s.state = VfSessionState::Running;
                s.nominal_latency_frames = nominal_frames;
                s.nominal_latency_ms = nominal_ms;
                s.last_error = None;
                s.dll_conflict_detected = dll_conflict;
            });
            core.logger.log(
                VfLogLevel::Info,
                &format!(
                    "session running (backend={}, latency={nominal_ms:.1} ms)",
                    backend_name(backend)
                ),
            );
        }
        Ok(None) => {
            // Superseded by a newer configure/stop or coordinator shutdown.
        }
        Err(message) => {
            if cancelled() {
                return;
            }
            core.logger.log(VfLogLevel::Error, &message);
            mailbox.reset_active_engine(handoff);
            handoff.request_clear_port();
            if let Some(previous) = active.take() {
                previous.stop();
            }
            set_error_status(handoff, message);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_active_runtime(
    core: &CoreInner,
    handoff: &Arc<SharedHandoff>,
    mailbox: &Arc<CoordinatorMailbox>,
    generation: u64,
    config: &SessionConfigJson,
    key: ActiveEngineKey,
    enqueued_index_ratio_revision: u64,
    cancelled: &dyn Fn() -> bool,
) -> Result<Option<(ActiveRuntime, HostPort)>, String> {
    let host_format = AudioFormat {
        sample_rate: key.sample_rate,
        channels: key.channels,
    };
    host_format.validate().map_err(|e| e.to_string())?;

    let mut runtime_config = RuntimeConfig {
        backend: key.backend,
        backend_auto: false,
        speaker_id: key.speaker_id,
        directml_device_id: key.directml_device_id.clone(),
        conversion: handoff.controls.get(),
        ..RuntimeConfig::default()
    };
    runtime_config.tensorrt.profile = key.profile.clone();
    runtime_config.tensorrt.cache_directory =
        Some(config.tensorrt_cache_dir.clone().unwrap_or_else(|| {
            core.data_paths
                .tensorrt_pipelines_dir()
                .display()
                .to_string()
        }));
    if let Some(hubert) = config.hubert_source.as_ref() {
        runtime_config.tensorrt.hubert_source = Some(hubert.clone());
    }
    if let Some(rmvpe) = config.rmvpe_source.as_ref() {
        runtime_config.tensorrt.rmvpe_source = Some(rmvpe.clone());
    }

    let resolved_model_path = if let Some(model_path) = key.model_path.as_deref() {
        let inspection =
            vocal_model::inspect_model_artifact(model_path).map_err(|e| e.to_string())?;
        if !inspection.components.synth.present {
            return Err("select a voice model; this file contains only acoustic weights".into());
        }
        let has_explicit_trt_sources = key.backend == RuntimeBackend::TensorRtRtx
            && runtime_config.tensorrt.hubert_source.is_some()
            && runtime_config.tensorrt.rmvpe_source.is_some();
        if key.backend != RuntimeBackend::Passthrough
            && !inspection.components.automatic_tensor_rt
            && !has_explicit_trt_sources
        {
            let library_dir = core.data_paths.model_library_dir();
            let bound = vocal_runtime::prepare_offline_bundle(
                std::path::Path::new(model_path),
                Some(&library_dir),
                Some(&library_dir),
            )
            .map_err(|error| error.to_string())?;
            Some(bound.display().to_string())
        } else {
            Some(model_path.to_owned())
        }
    } else {
        None
    };

    if key.backend == RuntimeBackend::TensorRtRtx
        && let Some(model_path) = resolved_model_path.as_deref()
    {
        let cache_dir = PathBuf::from(
            runtime_config
                .tensorrt
                .cache_directory
                .as_deref()
                .unwrap_or_default(),
        );
        let prepared = prepare_tensorrt_pipeline_cancellable(
            &runtime_config,
            PrepareTensorRtOptions {
                model_path: Some(PathBuf::from(model_path)),
                hubert_source: runtime_config
                    .tensorrt
                    .hubert_source
                    .as_deref()
                    .map(PathBuf::from),
                rmvpe_source: runtime_config
                    .tensorrt
                    .rmvpe_source
                    .as_deref()
                    .map(PathBuf::from),
                cache_directory: Some(cache_dir),
            },
            cancelled,
            |event| {
                core.logger.log(
                    VfLogLevel::Info,
                    &format!("tensorrt prep: {}", event.message),
                );
            },
        )
        .map_err(|e| e.to_string())?;
        runtime_config.tensorrt = prepared.config;
        runtime_config.tensorrt_artifacts_path =
            Some(prepared.artifacts_path.display().to_string());
    }

    if cancelled() {
        return Ok(None);
    }

    let runtime = RuntimeContext::new(runtime_config.clone()).map_err(|e| e.to_string())?;
    let loaded_snapshot = if let Some(model_path) = resolved_model_path.as_deref() {
        runtime.load_model(model_path).map_err(|e| e.to_string())?
    } else {
        runtime
            .load_model_descriptor(ModelDescriptor {
                id: "passthrough".into(),
                display_name: "Passthrough".into(),
                architecture: "passthrough".into(),
                sample_rate: host_format.sample_rate,
                version: "1".into(),
            })
            .map_err(|e| e.to_string())?
    };

    let supports_retrieval = loaded_snapshot
        .engine
        .as_ref()
        .is_none_or(|engine| engine.supports_retrieval);
    // Serialize generation verification, capability publication, active key
    // registration, and index_ratio reconciliation under the mailbox writer
    // lock so no concurrent `set_controls` / `configure_async` can inject a
    // nonzero index_ratio into an indexless worker.
    {
        let mut guard = mailbox
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Check shutdown/superseded directly via `guard` instead of calling
        // `cancelled()` (which locks `mailbox.state` again and would deadlock).
        if guard.shutdown || generation != handoff.latest_generation.load(Ordering::Acquire) {
            return Ok(None);
        }
        handoff
            .supports_retrieval
            .store(supports_retrieval, Ordering::Release);
        reconcile_ratio(
            handoff,
            supports_retrieval,
            guard.index_ratio_revision,
            enqueued_index_ratio_revision,
            config.conversion,
        );
        guard.active_key = Some(key.clone());
    }

    runtime.start_processing().map_err(|e| e.to_string())?;

    let mut spec = SessionSpec::host_callback(
        host_format,
        runtime_config.input_format,
        runtime_config.output_format,
    );
    let margin_frames = ((u64::from(host_format.sample_rate) * u64::from(key.compute_margin_ms))
        / 1000)
        .max(spec.block_frames as u64) as usize;
    spec.buffer_policy = BufferPolicy::HostCallback {
        compute_margin_frames: margin_frames,
    };
    spec.worker_name = "vocal-ffi-model-worker".into();

    let failure_handoff = Arc::clone(handoff);
    let failure_mailbox = Arc::clone(mailbox);
    let worker_setup: Option<WorkerThreadSetup> = Some(Box::new(|_| Box::new(mmcss_pro_audio())));
    let (session, port) = match ProcessingSession::start_with_host_port_and_setup(
        runtime.clone(),
        spec,
        handoff.controls.clone(),
        Some(Arc::new(move |message| {
            failure_mailbox.reset_active_engine(&failure_handoff);
            set_error_status(&failure_handoff, message);
            failure_mailbox.wake.notify_one();
        })),
        worker_setup,
    ) {
        Ok(pair) => pair,
        Err(error) => {
            let _ = runtime.abort_processing_start();
            return Err(error.to_string());
        }
    };

    Ok(Some((
        ActiveRuntime {
            key,
            runtime,
            session,
        },
        port,
    )))
}

fn reconcile_ratio(
    handoff: &SharedHandoff,
    supports_retrieval: bool,
    live_revision: u64,
    enqueued_index_ratio_revision: u64,
    conversion: Option<vocal_types::ConversionConfig>,
) {
    if !supports_retrieval {
        let mut live = handoff.controls.get();
        if live.index_ratio > 0.0 {
            live.index_ratio = 0.0;
            let _ = handoff.controls.set(live);
        }
    } else if live_revision == enqueued_index_ratio_revision
        && let Some(requested) = conversion
        && requested.index_ratio > 0.0
    {
        let mut live = handoff.controls.get();
        live.index_ratio = requested.index_ratio;
        let _ = handoff.controls.set(live);
    }
}
fn canonical_profile(value: Option<&str>) -> &str {
    let name = value
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("realtime_44960");
    match name.to_ascii_lowercase().as_str() {
        "reference" => "reference",
        "legacy" => "legacy",
        "voice_changer" | "voice-changer" | "vc" | "11200" | "realtime_11200" | "fixed_11200" => {
            "voice_changer"
        }
        "low_latency" | "low-latency" | "lowlatency" | "21440" | "realtime_21440" => "low_latency",
        "balanced" | "rvc_webui_legacy" | "35520" | "realtime_35520" => "balanced",
        "rvc_webui" | "rvc_webui_current" | "webui" | "rvc" | "44960" | "realtime_44960"
        | "fixed_44960" | "applio" => "realtime_44960",
        _ => name,
    }
}
fn same_active_engine(active: &Option<ActiveEngineKey>, config: &SessionConfigJson) -> bool {
    let Some(active) = active else {
        return false;
    };
    let Ok(backend) = resolve_backend(config.backend.as_deref()) else {
        return false;
    };
    let normalized_model = config
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(ToOwned::to_owned);
    let profile = canonical_profile(config.profile.as_deref());
    active.model_path == normalized_model
        && active.backend == backend
        && active.profile == profile
        && active.speaker_id == config.speaker_id.unwrap_or(0)
        && active.sample_rate == config.sample_rate
        && active.channels == config.channels
        && active.compute_margin_ms == config.compute_margin_ms
        && active.directml_device_id == config.directml_device_id
        && active.tensorrt_cache_dir == config.tensorrt_cache_dir
        && active.hubert_source == config.hubert_source
        && active.rmvpe_source == config.rmvpe_source
}

fn poll_active_telemetry(
    handoff: &Arc<SharedHandoff>,
    mailbox: &CoordinatorMailbox,
    active: &mut Option<ActiveRuntime>,
) {
    let failed = active
        .as_ref()
        .and_then(|running| running.session.failure());
    if let Some(failure) = failed {
        // Detach the dead HostPort and tear down the failed runtime/worker so
        // VRAM and thread handles are released immediately on error.
        mailbox.reset_active_engine(handoff);
        handoff.request_clear_port();
        if let Some(dead) = active.take() {
            dead.stop();
        }
        handoff.reclaim_retired();
        set_error_status(handoff, failure);
        return;
    }
    let Some(running) = active.as_mut() else {
        return;
    };
    if let Some(sample) = running.session.sample_telemetry(None) {
        update_status(handoff, |s| {
            s.processing_ms = sample.processing_ms.unwrap_or(0.0);
            s.processing_load_percent = sample.processing_load_percent.unwrap_or(0.0);
            s.underflow_ms_per_second = sample.underflow_ms_per_second;
        });
    }
}

fn update_status(handoff: &SharedHandoff, f: impl FnOnce(&mut SharedStatus)) {
    let mut guard = handoff
        .status
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    f(&mut guard);
}

fn set_error_status(handoff: &SharedHandoff, message: String) {
    update_status(handoff, |s| {
        s.state = VfSessionState::Error;
        s.last_error = Some(message);
    });
}

fn resolve_backend(requested: Option<&str>) -> Result<RuntimeBackend, String> {
    let normalized = requested.map(str::trim).unwrap_or("auto");
    match normalized {
        "" | "auto" | "Auto" => {
            let catalog = vocal_runtime::detect_processing_backends();
            Ok(catalog.recommended)
        }
        "tensorRtRtx" | "tensorrt" | "tensorrt-rtx" => Ok(RuntimeBackend::TensorRtRtx),
        "directMl" | "directml" => Ok(RuntimeBackend::DirectMl),
        "rvcCpu" | "cpu" | "rvc-cpu" => Ok(RuntimeBackend::RvcCpu),
        "passthrough" | "Passthrough" => Ok(RuntimeBackend::Passthrough),
        other => Err(format!("unknown processing backend '{other}'")),
    }
}

fn backend_name(backend: RuntimeBackend) -> &'static str {
    match backend {
        RuntimeBackend::Passthrough => "passthrough",
        RuntimeBackend::RvcCpu => "rvcCpu",
        RuntimeBackend::DirectMl => "directMl",
        RuntimeBackend::TensorRtRtx => "tensorRtRtx",
    }
}

#[cfg(windows)]
struct DynamicMmcssGuard {
    module: windows_sys::Win32::Foundation::HMODULE,
    handle: *mut std::ffi::c_void,
    revert: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
}

#[cfg(windows)]
impl Drop for DynamicMmcssGuard {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && let Some(revert) = self.revert
        {
            unsafe {
                revert(self.handle);
            }
        }
        if !self.module.is_null() {
            unsafe {
                windows_sys::Win32::Foundation::FreeLibrary(self.module);
            }
        }
    }
}

/// Register the OBS inference worker thread with Windows MMCSS `"Pro Audio"`
/// so it is not preempted by video encoding or game rendering under load.
#[cfg(windows)]
fn mmcss_pro_audio() -> Option<DynamicMmcssGuard> {
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type SetFn = unsafe extern "system" fn(*const u16, *mut u32) -> *mut std::ffi::c_void;
    type RevertFn = unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;

    let dll: Vec<u16> = "avrt.dll\0".encode_utf16().collect();
    let module = unsafe { LoadLibraryW(dll.as_ptr()) };
    if module.is_null() {
        return None;
    }
    let set_sym =
        unsafe { GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr().cast()) };
    let rev_sym =
        unsafe { GetProcAddress(module, c"AvRevertMmThreadCharacteristics".as_ptr().cast()) };
    let (Some(set_raw), Some(rev_raw)) = (set_sym, rev_sym) else {
        unsafe {
            FreeLibrary(module);
        }
        return None;
    };
    let set_fn: SetFn = unsafe { std::mem::transmute(set_raw) };
    let revert_fn: RevertFn = unsafe { std::mem::transmute(rev_raw) };
    let task: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
    let mut task_index = 0_u32;
    let handle = unsafe { set_fn(task.as_ptr(), &mut task_index) };
    if handle.is_null() {
        unsafe {
            FreeLibrary(module);
        }
        return None;
    }
    Some(DynamicMmcssGuard {
        module,
        handle,
        revert: Some(revert_fn),
    })
}

#[cfg(not(windows))]
fn mmcss_pro_audio() -> Option<()> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_profiles_share_engine_keys() {
        assert_eq!(
            canonical_profile(Some("rvc_webui_legacy")),
            canonical_profile(Some("balanced"))
        );
        assert_eq!(
            canonical_profile(Some("21440")),
            canonical_profile(Some("low_latency"))
        );
    }
    #[test]
    fn overlapping_callbacks_reject_both_formats() {
        let session = SessionInner::new(CoreInner::new(
            None,
            crate::logging::HostLogger::new(None, std::ptr::null_mut()),
        ))
        .unwrap();
        // Pause the first callback in its exclusive section. Exercise the
        // exported C entry points from a second thread with the same handle.
        let guard = session.handoff.audio.enter().unwrap();
        thread::scope(|scope| {
            scope.spawn(|| unsafe {
                let mut sample = 0.0;
                let handle = std::ptr::from_ref(&session)
                    .cast_mut()
                    .cast::<crate::abi::VfSession>();
                assert_eq!(
                    crate::session_process_interleaved(
                        handle,
                        &mut sample,
                        1,
                        1,
                        std::ptr::null_mut()
                    ),
                    VfStatus::InvalidState
                );
                assert_eq!(
                    crate::session_process_planar(
                        handle,
                        &(&mut sample as *mut f32),
                        1,
                        1,
                        std::ptr::null_mut()
                    ),
                    VfStatus::InvalidState
                );
            });
        });
        drop(guard);
        assert!(unsafe { session.process_interleaved(&mut 0.0, 1, 1) }.is_ok());
    }
    fn indexless_key() -> ActiveEngineKey {
        ActiveEngineKey {
            model_path: Some("voice-no-index.vfrm".into()),
            backend: RuntimeBackend::Passthrough,
            profile: "realtime_44960".into(),
            speaker_id: 0,
            sample_rate: 48_000,
            channels: 2,
            compute_margin_ms: 10,
            directml_device_id: None,
            tensorrt_cache_dir: None,
            hubert_source: None,
            rmvpe_source: None,
        }
    }

    #[test]
    fn indexed_replacement_restores_only_unsuperseded_ratio() {
        for edited in [false, true] {
            let session = SessionInner {
                handoff: Arc::new(SharedHandoff::new(SessionControls::default())),
                audio_port: UnsafeCell::new(None),
                mailbox: Arc::new(CoordinatorMailbox::new()),
                coordinator: None,
            };
            session
                .handoff
                .supports_retrieval
                .store(false, Ordering::Release);
            session.mailbox.state.lock().unwrap().active_key = Some(indexless_key());
            let ratio = if edited { 0.7f32 } else { 0.5 };
            let cfg = serde_json::from_value(serde_json::json!({
                "modelPath": "voice-with-index.vfrm",
                "backend": "passthrough",
                "computeMarginMs": 10,
                "conversion": { "indexRatio": ratio, "pitchSemitones": 4.0 }
            }))
            .unwrap();
            session.configure_async(cfg).unwrap();
            let Some(Some(PendingCommand::Configure {
                config,
                index_ratio_revision,
                ..
            })) = session.mailbox.take_or_wait(Some(Duration::ZERO))
            else {
                panic!()
            };
            assert_eq!(session.handoff.controls.get().index_ratio, 0.0);
            assert_eq!(session.handoff.controls.get().pitch_semitones, 4.0);
            if edited {
                session
                    .set_controls_json(serde_json::from_str(r#"{"indexRatio":0.0}"#).unwrap())
                    .unwrap();
            }
            reconcile_ratio(
                &session.handoff,
                true,
                session.mailbox.state.lock().unwrap().index_ratio_revision,
                index_ratio_revision,
                config.conversion,
            );

            assert_eq!(
                session.handoff.controls.get().index_ratio,
                if edited { 0.0 } else { ratio }
            );
        }
    }
    #[test]
    fn concurrent_controls_leave_the_newest_command_and_matching_live_edits() {
        let mailbox = CoordinatorMailbox::new();
        let handoff = SharedHandoff::new(SessionControls::default());
        let gate = std::sync::Barrier::new(3);
        thread::scope(|scope| {
            for bypass in [None, Some(false), Some(true)] {
                let (mailbox, handoff, gate) = (&mailbox, &handoff, &gate);
                scope.spawn(move || {
                    gate.wait();
                    for _ in 0..128 {
                        let config = bypass.map(|value| {
                            Box::new(
                                serde_json::from_value(serde_json::json!({"bypass":value}))
                                    .unwrap(),
                            )
                        });
                        mailbox.send(handoff, config).unwrap();
                    }
                });
            }
        });
        let command = mailbox.take_or_wait(Some(Duration::ZERO)).unwrap().unwrap();
        let generation = match command {
            PendingCommand::Stop { generation } => generation,
            PendingCommand::Configure {
                generation, config, ..
            } => {
                assert_eq!(config.bypass, Some(handoff.controls.is_bypassed()));
                generation
            }
        };
        assert_eq!(generation, 384);
        assert_eq!(
            handoff.latest_generation.load(Ordering::Acquire),
            generation
        );
        mailbox.send(&handoff, None).unwrap();
        assert!(matches!(
            mailbox.take_or_wait(Some(Duration::ZERO)),
            Some(Some(PendingCommand::Stop { generation: 385 }))
        ));
    }

    #[test]
    fn set_controls_rejects_nonzero_index_ratio_without_retrieval_index() {
        let core = CoreInner::new(
            None,
            crate::logging::HostLogger::new(None, std::ptr::null_mut()),
        );
        let session = SessionInner::new(core).unwrap();
        session
            .handoff
            .supports_retrieval
            .store(false, Ordering::Release);
        let valid = VfConversionControls {
            pitch_semitones: 2.5,
            index_ratio: 0.0,
            ..VfConversionControls::default()
        };
        session.set_controls(valid).unwrap();

        let mut invalid = valid;
        invalid.pitch_semitones = 5.0;
        invalid.index_ratio = 0.35;
        assert!(session.set_controls(invalid).is_err());

        let current = session.handoff.controls.get();
        assert_eq!(current.pitch_semitones, 2.5);
        assert_eq!(current.index_ratio, 0.0);
    }

    #[test]
    fn set_controls_json_updates_response_threshold_and_legacy_set_controls_preserves_it() {
        let core = CoreInner::new(
            None,
            crate::logging::HostLogger::new(None, std::ptr::null_mut()),
        );
        let session = SessionInner::new(core).unwrap();
        let patch: LiveControlsJson =
            serde_json::from_str(r#"{"responseThresholdDb":-38.0,"rmsMixRate":0.3,"bypass":true}"#)
                .unwrap();
        session.set_controls_json(patch).unwrap();
        let after_json = session.handoff.controls.get();
        assert_eq!(after_json.response_threshold_db, -38.0);
        assert_eq!(after_json.rms_mix_rate, 0.3);
        assert!(session.handoff.controls.is_bypassed());

        // Legacy ABI 1.1 `set_controls` must not clobber `response_threshold_db`.
        let legacy = VfConversionControls {
            pitch_semitones: 1.5,
            rms_mix_rate: 0.4,
            bypass: 0,
            ..VfConversionControls::default()
        };
        session.set_controls(legacy).unwrap();
        let after_legacy = session.handoff.controls.get();
        assert_eq!(after_legacy.pitch_semitones, 1.5);
        assert_eq!(after_legacy.rms_mix_rate, 0.4);
        assert_eq!(after_legacy.response_threshold_db, -38.0);
        assert!(!session.handoff.controls.is_bypassed());

        // Out-of-range threshold is rejected without corrupting state.
        let bad: LiveControlsJson = serde_json::from_str(r#"{"responseThresholdDb":5.0}"#).unwrap();
        assert!(session.set_controls_json(bad).is_err());
        assert_eq!(session.handoff.controls.get().response_threshold_db, -38.0);

        // Partial nested `autoPitch` updates preserve omitted sibling fields.
        let disable_ap: LiveControlsJson =
            serde_json::from_str(r#"{"autoPitch":{"enabled":false}}"#).unwrap();
        session.set_controls_json(disable_ap).unwrap();
        let set_target: LiveControlsJson =
            serde_json::from_str(r#"{"autoPitch":{"targetHz":195.0}}"#).unwrap();
        session.set_controls_json(set_target).unwrap();
        let after_partial_ap = session.handoff.controls.get();
        assert!(!after_partial_ap.auto_pitch.enabled);
        assert_eq!(after_partial_ap.auto_pitch.target_hz, 195.0);

        // Gate-only JSON patch must not bump `index_ratio_revision`.
        let rev_before = session.mailbox.state.lock().unwrap().index_ratio_revision;
        let gate_only: LiveControlsJson =
            serde_json::from_str(r#"{"responseThresholdDb":-45.0}"#).unwrap();
        session.set_controls_json(gate_only).unwrap();
        assert_eq!(
            session.mailbox.state.lock().unwrap().index_ratio_revision,
            rev_before
        );
    }

    #[test]
    fn configure_async_rejects_nonzero_index_ratio_on_unchanged_indexless_engine() {
        let core = CoreInner::new(
            None,
            crate::logging::HostLogger::new(None, std::ptr::null_mut()),
        );
        let session = SessionInner::new(core).unwrap();
        session.mailbox.state.lock().unwrap().active_key = Some(indexless_key());
        session
            .handoff
            .supports_retrieval
            .store(false, Ordering::Release);

        let same_engine_invalid = SessionConfigJson {
            model_path: Some("voice-no-index.vfrm".into()),
            backend: Some("passthrough".into()),
            profile: Some("realtime_44960".into()),
            speaker_id: Some(0),
            sample_rate: 48_000,
            channels: 2,
            compute_margin_ms: 10,
            conversion: Some(ConversionConfig {
                index_ratio: 0.5,
                pitch_semitones: 4.0,
                ..ConversionConfig::default()
            }),
            bypass: Some(false),
            directml_device_id: None,
            tensorrt_cache_dir: None,
            hubert_source: None,
            rmvpe_source: None,
        };
        assert!(session.configure_async(same_engine_invalid).is_err());
        assert_eq!(session.handoff.controls.get().index_ratio, 0.0);
        assert_eq!(session.handoff.controls.get().pitch_semitones, 0.0);

        // Switching to a different voice with index_ratio > 0 is accepted by the
        // mailbox, while keeping the currently running indexless worker at 0.0
        // until the replacement model loads.
        let switching_model = SessionConfigJson {
            model_path: Some("voice-with-index.vfrm".into()),
            backend: Some("passthrough".into()),
            profile: Some("realtime_44960".into()),
            speaker_id: Some(0),
            sample_rate: 48_000,
            channels: 2,
            compute_margin_ms: 10,
            conversion: Some(ConversionConfig {
                index_ratio: 0.5,
                pitch_semitones: 2.0,
                ..ConversionConfig::default()
            }),
            bypass: Some(false),
            directml_device_id: None,
            tensorrt_cache_dir: None,
            hubert_source: None,
            rmvpe_source: None,
        };
        session.configure_async(switching_model).unwrap();
        assert_eq!(session.handoff.controls.get().index_ratio, 0.0);
        assert_eq!(session.handoff.controls.get().pitch_semitones, 2.0);
    }

    #[test]
    fn configure_async_passthrough_runs_and_stops_without_deadlocking() {
        let core = CoreInner::new(
            None,
            crate::logging::HostLogger::new(None, std::ptr::null_mut()),
        );
        let session = SessionInner::new(core).unwrap();
        session
            .configure_async(SessionConfigJson {
                model_path: None,
                backend: Some("passthrough".into()),
                profile: Some("realtime_44960".into()),
                speaker_id: Some(0),
                sample_rate: 48_000,
                channels: 2,
                compute_margin_ms: 10,
                conversion: Some(ConversionConfig::default()),
                bypass: Some(false),
                directml_device_id: None,
                tensorrt_cache_dir: None,
                hubert_source: None,
                rmvpe_source: None,
            })
            .unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if session.status().state == VfSessionState::Running as i32 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            session.status().state,
            VfSessionState::Running as i32,
            "coordinator must reach Running without deadlocking on mailbox lock"
        );

        session.stop_async().unwrap();
        let stop_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < stop_deadline {
            if session.status().state == VfSessionState::Idle as i32 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(session.status().state, VfSessionState::Idle as i32);
    }
}
