//! Device-agnostic real-time processing session.
//!
//! Owns the dedicated model worker thread, transfers and returns the
//! [`vocal_engine::InferenceEngine`] lease with [`vocal_runtime::RuntimeContext`],
//! reads live [`SessionControls`] before every inference batch, validates
//! finite output, and guarantees `complete_worker` on every exit path.

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use thiserror::Error;
use vocal_audio::{
    AudioError, AudioLatencySnapshot, AudioLatencyStats, DuplexWorkerAdapter, RealtimeBufferConfig,
    StreamConfig, StreamIo, StreamQueueConfig, WorkerInputPolicy, WorkerIo, WorkerSchedule,
    WorkerWakeHandle,
};
use vocal_engine::InferenceEngine;
use vocal_runtime::{RuntimeContext, RuntimeError};
use vocal_types::{AudioFormat, TypesError};

use crate::controls::SessionControls;
use crate::port::HostPort;
use crate::telemetry::{AudioSample, AudioSampler, WorkerCounters, WorkerTelemetry};

const WORKER_WAIT: Duration = Duration::from_millis(200);
static SESSION_ID: AtomicU64 = AtomicU64::new(0);

/// Optional thread-local setup hook invoked on the worker thread before
/// entering the inference loop (e.g. Windows MMCSS `"Pro Audio"` registration).
/// The returned guard stays alive on the worker thread until the loop exits.
pub type WorkerThreadSetup = Box<dyn FnOnce(&WorkerIo) -> Box<dyn Any> + Send>;

/// Optional callback invoked when the worker fails unexpectedly.
pub type FailureCallback = Arc<dyn Fn(String) + Send + Sync>;

/// Optional completion hook for standalone engine sessions (primarily tests).
pub type EngineCompletionHook =
    Box<dyn FnOnce(Box<dyn InferenceEngine>, Option<(String, String)>) + Send>;

/// Buffer sizing policy for a processing session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BufferPolicy {
    /// Separate capture and render clocks (WASAPI/cpal desktop devices).
    DualClock,
    /// Single-clock host audio callback (OBS audio filter, DAW plugin).
    HostCallback {
        /// Additional compute safety margin in host frames on top of one model
        /// batch (e.g., 480–960 frames for 10–20 ms at 48 kHz).
        compute_margin_frames: usize,
    },
}

/// Configuration for starting a host-callback [`ProcessingSession`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionSpec {
    /// Host callback audio format (capture and render share one clock/format).
    pub host_format: AudioFormat,
    /// Logical model input format (typically `RuntimeConfig::input_format`).
    pub processing_format: AudioFormat,
    /// Logical model output format (typically `RuntimeConfig::output_format`).
    pub logical_output_format: AudioFormat,
    /// Ring block size in host frames (e.g. 480 for 10 ms at 48 kHz).
    pub block_frames: usize,
    /// Baseline ring queue depth in blocks.
    pub queue_blocks: usize,
    /// Buffering policy used to derive input/output ring sizes and prefill.
    pub buffer_policy: BufferPolicy,
    /// Worker thread name for diagnostics and profilers.
    pub worker_name: String,
}

impl SessionSpec {
    fn buffering(
        &self,
        stream: StreamConfig,
        batch_frames: usize,
    ) -> Result<(RealtimeBufferConfig, usize), AudioError> {
        match self.buffer_policy {
            BufferPolicy::DualClock => {
                Ok((RealtimeBufferConfig::for_batch(stream, batch_frames)?, 0))
            }
            BufferPolicy::HostCallback {
                compute_margin_frames,
            } => {
                let host_batch = (batch_frames as u128 * u128::from(self.host_format.sample_rate))
                    .div_ceil(u128::from(self.processing_format.sample_rate));
                let host_batch = usize::try_from(host_batch)
                    .map_err(|_| AudioError::InvalidConfig("host batch overflow".into()))?;
                let mut config = RealtimeBufferConfig::for_host_callback(
                    stream,
                    host_batch,
                    compute_margin_frames,
                )?;
                config.batch_frames = batch_frames;
                let blocks = host_batch.div_ceil(stream.block_frames)
                    + compute_margin_frames.div_ceil(stream.block_frames).max(1);
                let startup = blocks.checked_mul(stream.block_frames).ok_or_else(|| {
                    AudioError::InvalidConfig("host startup delay overflow".into())
                })?;
                // Resampling may retain up to one converter delay block plus one
                // fractional block in the output adapter; keep full-batch prefill
                // minus that bounded slack so batch #1 still primes without
                // letting a concurrent multi-block callback exit priming on block 0.
                if self.host_format.sample_rate != self.processing_format.sample_rate
                    || self.host_format.sample_rate != self.logical_output_format.sample_rate
                {
                    config.queues.render_prefill_blocks =
                        config.queues.render_prefill_blocks.saturating_sub(2).max(1);
                }
                Ok((config, startup))
            }
        }
    }

    pub fn host_callback(
        host_format: AudioFormat,
        processing_format: AudioFormat,
        logical_output_format: AudioFormat,
    ) -> Self {
        let block_frames = (host_format.sample_rate as usize / 100).max(64);
        Self {
            host_format,
            processing_format,
            logical_output_format,
            block_frames,
            queue_blocks: 3,
            buffer_policy: BufferPolicy::HostCallback {
                compute_margin_frames: block_frames,
            },
            worker_name: "vocal-host-model-worker".into(),
        }
    }
}

/// Metadata reported by a running [`ProcessingSession`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionMetadata {
    pub session_id: String,
    pub conversion_delay_micros: u64,
    pub processing_batch_frames: usize,
    pub playback_prefill_micros: u64,
    pub queues: StreamQueueConfig,
}

#[derive(Debug, Error)]
pub enum SessionError {
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Types(#[from] TypesError),
    #[error("failed to spawn model worker thread: {0}")]
    SpawnFailed(String),
    #[error("model worker exited before receiving its engine")]
    WorkerStartupFailed,
    #[error("model worker startup cancelled by stop")]
    WorkerStartupCancelled,
    #[error("model worker initialization failed: {0}")]
    WorkerInitialization(String),
}

enum EngineLease {
    Runtime {
        runtime: RuntimeContext,
        generation: u64,
        engine: Box<dyn InferenceEngine>,
    },
    Direct {
        engine: Box<dyn InferenceEngine>,
        on_complete: Option<EngineCompletionHook>,
    },
}

impl EngineLease {
    /// A stop during setup cancels activation without failing the runtime.
    fn initialize(&mut self) -> Result<bool, (String, String)> {
        match self {
            Self::Runtime {
                runtime,
                generation,
                ..
            } => {
                // RuntimeContext already reset the engine in start_processing.
                match runtime.activate_worker(*generation) {
                    Ok(()) => Ok(true),
                    Err(RuntimeError::State { .. })
                        if runtime.snapshot().is_ok_and(|s| {
                            s.lifecycle == vocal_types::LifecycleState::Stopping
                        }) =>
                    {
                        Ok(false)
                    }
                    Err(error) => Err((error.code().into(), error.to_string())),
                }
            }
            Self::Direct { engine, .. } => engine
                .reset_stream()
                .map(|_| true)
                .map_err(|error| (error.code().into(), error.to_string())),
        }
    }

    fn engine_mut(&mut self) -> &mut dyn InferenceEngine {
        match self {
            Self::Runtime { engine, .. } | Self::Direct { engine, .. } => engine.as_mut(),
        }
    }

    fn complete(self, failure: Option<(String, String)>) {
        match self {
            Self::Runtime {
                runtime,
                generation,
                engine,
            } => {
                let _ = runtime.complete_worker(generation, engine, failure);
            }
            Self::Direct {
                engine,
                on_complete,
            } => {
                if let Some(hook) = on_complete {
                    hook(engine, failure);
                }
            }
        }
    }
}

/// Active voice-conversion worker session decoupled from any platform audio
/// device backend.
pub struct ProcessingSession {
    stop: Arc<AtomicBool>,
    wake: WorkerWakeHandle,
    worker_alive: Arc<AtomicBool>,
    failure_message: Arc<Mutex<Option<String>>>,
    join: Option<JoinHandle<()>>,
    telemetry: Arc<WorkerTelemetry>,
    controls: SessionControls,
    latency: Option<Arc<AudioLatencyStats>>,
    render_format: AudioFormat,
    metadata: SessionMetadata,
    sampler: AudioSampler,
}

impl ProcessingSession {
    /// Start a session backed by a caller-supplied [`WorkerIo`] (used by the
    /// desktop frontend where `audio_host` manages physical device streams).
    ///
    /// The caller must have transitioned `runtime` into `Running` via
    /// `runtime.start_processing()` before calling this constructor.
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_worker_io(
        runtime: RuntimeContext,
        worker: WorkerIo,
        processing_format: AudioFormat,
        logical_output_format: AudioFormat,
        buffering: RealtimeBufferConfig,
        controls: SessionControls,
        worker_name: String,
        on_failure: Option<FailureCallback>,
        worker_setup: Option<WorkerThreadSetup>,
    ) -> Result<Self, SessionError> {
        let render_format = worker.output.config().format;
        let queues = StreamQueueConfig::new(
            worker.input.config().queue_blocks,
            worker.output.config().queue_blocks,
        )
        .with_render_prefill(buffering.queues.render_prefill_blocks);
        Self::start_internal(
            worker,
            processing_format,
            logical_output_format,
            render_format,
            buffering,
            queues,
            controls,
            worker_name,
            on_failure,
            worker_setup,
            None,
            move || {
                let (generation, engine) = runtime.take_engine_for_worker()?;
                Ok(EngineLease::Runtime {
                    runtime,
                    generation,
                    engine,
                })
            },
        )
    }

    /// Start a single-clock host-callback session and return both the control
    /// handle and the real-time [`HostPort`] for audio callbacks.
    ///
    /// The caller must have transitioned `runtime` into `Running` via
    /// `runtime.start_processing()` before calling this constructor.
    pub fn start_with_host_port(
        runtime: RuntimeContext,
        spec: SessionSpec,
        controls: SessionControls,
        on_failure: Option<FailureCallback>,
    ) -> Result<(Self, HostPort), SessionError> {
        Self::start_with_host_port_and_setup(runtime, spec, controls, on_failure, None)
    }

    /// Start a single-clock host-callback session with an optional worker
    /// thread setup hook (e.g. Windows MMCSS `"Pro Audio"` registration).
    pub fn start_with_host_port_and_setup(
        runtime: RuntimeContext,
        spec: SessionSpec,
        controls: SessionControls,
        on_failure: Option<FailureCallback>,
        worker_setup: Option<WorkerThreadSetup>,
    ) -> Result<(Self, HostPort), SessionError> {
        spec.host_format.validate()?;
        spec.processing_format.validate()?;
        spec.logical_output_format.validate()?;

        let stream_config = StreamConfig {
            format: spec.host_format,
            block_frames: spec.block_frames,
            queue_blocks: spec.queue_blocks,
        }
        .validate()?;
        let batch_frames = runtime.processing_batch_frames()?;
        let (buffering, startup_frames) = spec.buffering(stream_config, batch_frames)?;
        let io = StreamIo::new_duplex(stream_config, stream_config, buffering.queues)?;
        let (device, worker) = io.split();
        let latency = Arc::new(AudioLatencyStats::default());

        let mut session = Self::start_internal(
            worker,
            spec.processing_format,
            spec.logical_output_format,
            spec.host_format,
            buffering,
            buffering.queues,
            controls.clone(),
            spec.worker_name,
            on_failure,
            worker_setup,
            Some(Arc::clone(&latency)),
            move || {
                let (generation, engine) = runtime.take_engine_for_worker()?;
                Ok(EngineLease::Runtime {
                    runtime,
                    generation,
                    engine,
                })
            },
        )?;

        if startup_frames > 0 {
            session.metadata.playback_prefill_micros = (startup_frames as u128 * 1_000_000
                / u128::from(stream_config.format.sample_rate))
                as u64;
        }
        let port = HostPort::new(
            device,
            startup_frames,
            stream_config,
            buffering.queues,
            latency,
            Arc::clone(&session.worker_alive),
            controls,
            session.metadata.conversion_delay_micros,
            session.metadata.processing_batch_frames,
        )?;
        Ok((session, port))
    }

    /// Start a host-callback session directly around an explicit
    /// [`InferenceEngine`] without going through [`RuntimeContext`]. Useful for
    /// deterministic tests and custom embeddings.
    pub fn start_with_host_port_for_engine(
        engine: Box<dyn InferenceEngine>,
        spec: SessionSpec,
        controls: SessionControls,
        on_failure: Option<FailureCallback>,
        on_complete: Option<EngineCompletionHook>,
    ) -> Result<(Self, HostPort), SessionError> {
        spec.host_format.validate()?;
        spec.processing_format.validate()?;
        spec.logical_output_format.validate()?;

        let stream_config = StreamConfig {
            format: spec.host_format,
            block_frames: spec.block_frames,
            queue_blocks: spec.queue_blocks,
        }
        .validate()?;
        let batch_frames = engine.preferred_batch_frames(spec.processing_format);
        let (buffering, startup_frames) = spec.buffering(stream_config, batch_frames)?;
        let io = StreamIo::new_duplex(stream_config, stream_config, buffering.queues)?;
        let (device, worker) = io.split();
        let latency = Arc::new(AudioLatencyStats::default());

        let mut session = Self::start_internal(
            worker,
            spec.processing_format,
            spec.logical_output_format,
            spec.host_format,
            buffering,
            buffering.queues,
            controls.clone(),
            spec.worker_name,
            on_failure,
            None,
            Some(Arc::clone(&latency)),
            move || {
                Ok(EngineLease::Direct {
                    engine,
                    on_complete,
                })
            },
        )?;

        if startup_frames > 0 {
            session.metadata.playback_prefill_micros = (startup_frames as u128 * 1_000_000
                / u128::from(stream_config.format.sample_rate))
                as u64;
        }
        let port = HostPort::new(
            device,
            startup_frames,
            stream_config,
            buffering.queues,
            latency,
            Arc::clone(&session.worker_alive),
            controls,
            session.metadata.conversion_delay_micros,
            session.metadata.processing_batch_frames,
        )?;
        Ok((session, port))
    }

    #[allow(clippy::too_many_arguments)]
    fn start_internal(
        mut worker: WorkerIo,
        processing_format: AudioFormat,
        logical_output_format: AudioFormat,
        render_format: AudioFormat,
        buffering: RealtimeBufferConfig,
        queues: StreamQueueConfig,
        controls: SessionControls,
        worker_name: String,
        on_failure: Option<FailureCallback>,
        worker_setup: Option<WorkerThreadSetup>,
        latency: Option<Arc<AudioLatencyStats>>,
        acquire_lease: impl FnOnce() -> Result<EngineLease, SessionError>,
    ) -> Result<Self, SessionError> {
        let wake = worker.wake_handle();
        let started = Instant::now();
        let mut adapter = DuplexWorkerAdapter::with_batch_frames(
            &worker,
            processing_format,
            logical_output_format,
            buffering.batch_frames,
        )?;
        let conversion_delay_micros = adapter.conversion_delay_micros();
        let processing_batch_frames = buffering
            .batch_frames
            .max(worker.input.config().block_frames);
        let playback_prefill_micros = worker.output.config().block_duration().as_micros() as u64
            * queues.render_prefill_blocks as u64;

        // Spawn first so a failed OS thread creation leaves any runtime engine
        // lease untouched.
        let (lease_tx, lease_rx) = std::sync::mpsc::sync_channel::<EngineLease>(1);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker_alive = Arc::new(AtomicBool::new(true));
        let worker_alive_flag = Arc::clone(&worker_alive);
        let failure_message = Arc::new(Mutex::new(None::<String>));
        let worker_failure_message = Arc::clone(&failure_message);
        let telemetry = Arc::new(WorkerTelemetry::default());
        let worker_telemetry = Arc::clone(&telemetry);
        let worker_controls = controls.clone();

        let join = thread::Builder::new()
            .name(worker_name)
            .spawn(move || {
                let Ok(lease) = lease_rx.recv() else {
                    worker_alive_flag.store(false, Ordering::Release);
                    return;
                };
                let mut lease = lease;
                let mut ready = Some(ready_tx);
                let mut failure: Option<(String, String)> = None;
                let mut report_message: Option<String> = None;
                let schedule = WorkerSchedule {
                    input_policy: WorkerInputPolicy::Fifo,
                    timeout: Some(WORKER_WAIT),
                };
                let mut sequence = 0_u64;

                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _thread_guard = worker_setup.map(|setup| setup(&worker));
                    match lease.initialize() {
                        Ok(true) => {}
                        Ok(false) => return,
                        Err(error) => {
                            worker_telemetry.failures.fetch_add(1, Ordering::Relaxed);
                            report_message = Some(error.1.clone());
                            failure = Some(error);
                            return;
                        }
                    }
                    let (_binding, mut seen_recalibration) =
                        worker_controls.bind_capture(worker.input.claimed_sequence_handle());
                    if ready.take().unwrap().send(Ok(())).is_err() {
                        return;
                    }
                    while !worker_stop.load(Ordering::Acquire) {
                        if adapter.needs_input()
                            && worker_controls.pitch_recalibration_generation()
                                == seen_recalibration
                            && !worker.input.wait_for_data(schedule.timeout)
                        {
                            continue;
                        }
                        let recal_gen = worker_controls.pitch_recalibration_generation();
                        if recal_gen != seen_recalibration {
                            // Exclude every capture block already claimed by the
                            // producer (committed ring blocks, partial staged
                            // assembler blocks, and any in-flight multi-block
                            // capture callback) plus any input resampler FIR
                            // flush blocks before unlocking pitch matching.
                            let (recal_gen, boundary) = worker_controls.recalibration_snapshot();
                            let claimed =
                                boundary.unwrap_or_else(|| worker.input.claimed_sequence());
                            let boundary_sequence = if claimed == 0 {
                                0
                            } else {
                                claimed
                                    .saturating_add(adapter.input_resampler_flush_blocks() as u64)
                            };
                            adapter.mark_input_boundary_sequence(boundary_sequence);
                            seen_recalibration = recal_gen;
                        }
                        if adapter.input_boundary_drained() {
                            adapter.clear_input_boundary();
                            if let Err(error) = lease.engine_mut().recalibrate_pitch() {
                                worker_telemetry.failures.fetch_add(1, Ordering::Relaxed);
                                failure = Some((error.code().into(), error.to_string()));
                                report_message = Some(error.to_string());
                                worker_stop.store(true, Ordering::Release);
                                break;
                            }
                        }
                        let conversion = worker_controls.get();
                        let step = adapter.process_batch_into(
                            &mut worker,
                            schedule,
                            |format, input, discontinuity, output| {
                                let step_started = Instant::now();
                                let engine = lease.engine_mut();
                                if let Err(error) = (|| {
                                    if discontinuity {
                                        engine.reset_stream()?;
                                    }
                                    engine.process_samples_into(
                                        format, input, sequence, conversion, output,
                                    )
                                })() {
                                    failure = Some((error.code().into(), error.to_string()));
                                    return Err(AudioError::Processing(error.to_string()));
                                }
                                worker_telemetry.processing_micros.fetch_add(
                                    step_started.elapsed().as_micros() as u64,
                                    Ordering::Relaxed,
                                );
                                worker_telemetry.processed_audio_micros.fetch_add(
                                    (input.len() / usize::from(format.channels)) as u64 * 1_000_000
                                        / u64::from(format.sample_rate),
                                    Ordering::Relaxed,
                                );
                                worker_telemetry
                                    .processed_blocks
                                    .fetch_add(1, Ordering::Relaxed);
                                sequence = sequence.wrapping_add(1);
                                Ok(())
                            },
                        );
                        if step.is_ok() && adapter.input_boundary_drained() {
                            adapter.clear_input_boundary();
                            if let Err(error) = lease.engine_mut().recalibrate_pitch() {
                                worker_telemetry.failures.fetch_add(1, Ordering::Relaxed);
                                failure = Some((error.code().into(), error.to_string()));
                                report_message = Some(error.to_string());
                                worker_stop.store(true, Ordering::Release);
                                break;
                            }
                        }
                        match step {
                            Ok((input_frames, output_frames)) => {
                                worker_telemetry
                                    .input_frames
                                    .fetch_add(input_frames as u64, Ordering::Relaxed);
                                worker_telemetry
                                    .output_frames
                                    .fetch_add(output_frames as u64, Ordering::Relaxed);
                            }
                            Err(
                                AudioError::Timeout
                                | AudioError::QueueEmpty
                                | AudioError::QueueFull,
                            ) => {}
                            Err(error) => {
                                worker_telemetry.failures.fetch_add(1, Ordering::Relaxed);
                                if failure.is_none() {
                                    failure = Some(("audio.worker".into(), error.to_string()));
                                }
                                report_message = Some(error.to_string());
                                worker_stop.store(true, Ordering::Release);
                                break;
                            }
                        }
                    }
                }));

                if result.is_err() {
                    worker_telemetry.failures.fetch_add(1, Ordering::Relaxed);
                    failure = Some((
                        "audio.worker_panic".into(),
                        "audio model worker panicked".into(),
                    ));
                    report_message = Some("audio worker panicked".into());
                    worker_stop.store(true, Ordering::Release);
                }
                // Store the diagnostic failure message BEFORE marking the
                // worker dead so `session.failure()` never observes `!alive`
                // with `failure_message == None` and returns a generic fallback.
                if let Some(message) = report_message.as_ref()
                    && let Ok(mut guard) = worker_failure_message.lock()
                {
                    *guard = Some(message.clone());
                }
                worker_alive_flag.store(false, Ordering::Release);
                lease.complete(failure);
                if let Some(ready) = ready {
                    // The constructor owns startup errors. Do not invoke a callback
                    // that might need a lock still held by its caller.
                    let error = report_message
                        .map(SessionError::WorkerInitialization)
                        .unwrap_or(SessionError::WorkerStartupCancelled);
                    let _ = ready.send(Err(error));
                } else if let (Some(message), Some(callback)) = (report_message, on_failure) {
                    callback(message);
                }
            })
            .map_err(|error| SessionError::SpawnFailed(error.to_string()))?;

        let lease = match acquire_lease() {
            Ok(lease) => lease,
            Err(error) => {
                drop(lease_tx);
                let _ = join.join();
                return Err(error);
            }
        };
        if let Err(error) = lease_tx.send(lease) {
            error.0.complete(None);
            let _ = join.join();
            return Err(SessionError::WorkerStartupFailed);
        }

        if let Err(error) = ready_rx
            .recv()
            .unwrap_or(Err(SessionError::WorkerStartupFailed))
        {
            let _ = join.join();
            return Err(error);
        }

        Ok(Self {
            stop,
            wake,
            worker_alive,
            failure_message,
            join: Some(join),
            telemetry,
            controls,
            latency,
            render_format,
            metadata: SessionMetadata {
                session_id: SESSION_ID.fetch_add(1, Ordering::Relaxed).to_string(),
                conversion_delay_micros,
                processing_batch_frames,
                playback_prefill_micros,
                queues,
            },
            sampler: AudioSampler::new(started),
        })
    }

    pub fn metadata(&self) -> &SessionMetadata {
        &self.metadata
    }

    pub fn controls(&self) -> &SessionControls {
        &self.controls
    }

    pub fn is_alive(&self) -> bool {
        self.worker_alive.load(Ordering::Acquire)
    }

    pub fn failure(&self) -> Option<String> {
        if let Ok(guard) = self.failure_message.lock()
            && let Some(message) = guard.as_ref()
        {
            return Some(message.clone());
        }
        if !self.is_alive() {
            return Some("audio model worker exited unexpectedly".to_owned());
        }
        None
    }

    pub fn counters(&self) -> WorkerCounters {
        self.telemetry.snapshot()
    }

    /// Sample bounded interval telemetry. Pass `external_latency` when the
    /// transport owns its own [`AudioLatencyStats`] (e.g. desktop `AudioStream`),
    /// or `None` to use the session's built-in host-port latency stats.
    pub fn sample_telemetry(
        &mut self,
        external_latency: Option<AudioLatencySnapshot>,
    ) -> Option<AudioSample> {
        let latency =
            external_latency.or_else(|| self.latency.as_ref().map(|stats| stats.snapshot()));
        self.sampler
            .sample(Instant::now(), self.counters(), latency, self.render_format)
    }

    /// Signal the worker thread to exit without blocking. Useful when the
    /// caller needs to drop an external device stream before joining the worker.
    pub fn signal_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.wake.notify_all();
    }

    /// Stop the worker thread and wait for engine return (`complete_worker`).
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.wake.notify_all();
        if let Some(join) = self.join.take()
            && join.thread().id() != thread::current().id()
        {
            let _ = join.join();
        }
    }
}

impl Drop for ProcessingSession {
    fn drop(&mut self) {
        self.stop();
    }
}
