use crate::audio_telemetry::{AudioSample, AudioSampler, WorkerCounters};
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use vocal_audio::{
    AudioError, DuplexWorkerAdapter, RealtimeBufferConfig, StreamConfig, StreamLifecycle,
    WorkerInputPolicy, WorkerSchedule,
};
use vocal_runtime::audio_host::{
    AudioRouteInfo, AudioStartError, AudioStream, OpenedAudioGraph, open_audio_stream,
};
use vocal_runtime::{RuntimeConfig, RuntimeContext};
use vocal_types::LifecycleState;

const WORKER_WAIT: Duration = Duration::from_millis(20);
static SESSION_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioTelemetry {
    pub active: bool,
    pub state: LifecycleState,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub session_id: Option<String>,
    pub sample: Option<AudioSample>,
    pub stream_state: String,
    pub route: Option<AudioRouteInfo>,
}

impl AudioTelemetry {
    pub fn stopped() -> Self {
        Self {
            state: LifecycleState::Stopped,
            stream_state: "Stopped".into(),
            ..Self::default()
        }
    }
}

#[derive(Debug, Default)]
struct WorkerTelemetry {
    input_frames: AtomicU64,
    output_frames: AtomicU64,
    processing_micros: AtomicU64,
    processed_blocks: AtomicU64,
    processed_audio_micros: AtomicU64,
    failures: AtomicU64,
}

pub struct AudioSession {
    stream: Option<AudioStream>,
    stop: Arc<AtomicBool>,
    worker_alive: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    telemetry: Arc<WorkerTelemetry>,
    input_device: String,
    output_device: String,
    route: AudioRouteInfo,
    session_id: String,
    sampler: AudioSampler,
}

impl AudioSession {
    #[cfg(test)]
    pub(crate) fn failed_worker(on_stop: impl FnOnce() + Send + 'static) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let join = thread::spawn(move || {
            while !worker_stop.load(Ordering::Acquire) {
                thread::yield_now();
            }
            on_stop();
        });
        let format = vocal_types::AudioFormat::MONO_48K;
        Self {
            stream: None,
            stop,
            worker_alive: Arc::new(AtomicBool::new(false)),
            join: Some(join),
            telemetry: Arc::default(),
            input_device: String::new(),
            output_device: String::new(),
            session_id: String::new(),
            sampler: AudioSampler::new(Instant::now()),
            route: AudioRouteInfo {
                backend: "test",
                fallback_reason: None,
                capture_format: format,
                render_format: format,
                processing_format: format,
                conversion_delay_micros: 0,
                processing_batch_frames: 0,
                playback_prefill_micros: 0,
            },
        }
    }

    pub fn start(
        config: &RuntimeConfig,
        runtime: RuntimeContext,
        report: Arc<dyn Fn(String) + Send + Sync>,
    ) -> Result<Self, AudioStartError> {
        let started = Instant::now();
        let stream_config = StreamConfig {
            format: config.input_format,
            block_frames: config.device.block_frames,
            queue_blocks: config.device.queue_blocks,
        };
        let batch_frames = runtime
            .processing_batch_frames()
            .map_err(|error| error.to_string())?;
        let buffering = RealtimeBufferConfig::for_batch(stream_config, batch_frames)
            .map_err(|error| error.to_string())?;
        let queues = buffering.queues;
        let OpenedAudioGraph {
            stream,
            mut worker,
            input_name,
            output_name,
            mut route,
        } = open_audio_stream(config, stream_config, queues, Arc::clone(&report))?;
        let mut adapter = DuplexWorkerAdapter::with_batch_frames(
            &worker,
            config.input_format,
            config.output_format,
            buffering.batch_frames,
        )
        .map_err(|error| error.to_string())?;
        route.conversion_delay_micros = adapter.conversion_delay_micros();
        route.processing_batch_frames = buffering.batch_frames.max(config.device.block_frames);
        route.playback_prefill_micros = worker.output.config().block_duration().as_micros() as u64
            * queues.render_prefill_blocks as u64;
        // Once the device graph is ready, transfer the mutable engine to the
        // dedicated model worker. The control actor keeps only metadata and
        // receives the engine back after this worker exits.
        // Spawn first. A failed OS thread creation must leave the idle engine
        // in the runtime, rather than dropping an already transferred lease.
        let (engine_tx, engine_rx) =
            std::sync::mpsc::sync_channel::<(u64, Box<dyn vocal_engine::InferenceEngine>)>(1);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let worker_alive = Arc::new(AtomicBool::new(true));
        let worker_alive_flag = Arc::clone(&worker_alive);
        let telemetry = Arc::new(WorkerTelemetry::default());
        let worker_telemetry = Arc::clone(&telemetry);
        let conversion = config.conversion;
        let worker_report = Arc::clone(&report);
        let worker_runtime = runtime.clone();
        let join = thread::Builder::new()
            .name("vocal-gui-model-worker".into())
            .spawn(move || {
                let Ok((worker_generation, engine)) = engine_rx.recv() else {
                    worker_alive_flag.store(false, Ordering::Release);
                    return;
                };
                #[cfg(windows)]
                let _mmcss = worker.register_mmcss("Pro Audio");
                let mut engine = Some(engine);
                let mut failure: Option<(String, String)> = None;
                let mut report_message: Option<String> = None;
                if let Err(error) = worker_runtime.activate_worker(worker_generation) {
                    worker_telemetry.failures.fetch_add(1, Ordering::Relaxed);
                    report_message = Some(error.to_string());
                    failure = Some((error.code().into(), error.to_string()));
                    worker_alive_flag.store(false, Ordering::Release);
                    worker_stop.store(true, Ordering::Release);
                }
                let schedule = WorkerSchedule {
                    // The model context must advance through continuous audio.
                    // Bounded queues absorb inference bursts without silently
                    // compressing captured time by discarding stale blocks.
                    input_policy: WorkerInputPolicy::Fifo,
                    timeout: Some(WORKER_WAIT),
                };
                let mut sequence = 0_u64;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if failure.is_some() {
                        return;
                    }
                    if let Some(worker_engine) = engine.as_mut()
                        && let Err(error) = worker_engine.reset_stream()
                    {
                        failure = Some((error.code().into(), error.to_string()));
                        report_message = Some(error.to_string());
                        worker_telemetry.failures.fetch_add(1, Ordering::Relaxed);
                        worker_stop.store(true, Ordering::Release);
                        return;
                    }
                    while !worker_stop.load(Ordering::Acquire) {
                        let result = adapter.process_batch_once(
                            &mut worker,
                            schedule,
                            |format, input, discontinuity| {
                                let started = Instant::now();
                                let Some(worker_engine) = engine.as_mut() else {
                                    return Err(AudioError::Processing(
                                        "model worker lost its engine ownership".into(),
                                    ));
                                };
                                let converted = match (|| {
                                    if discontinuity {
                                        worker_engine.reset_stream()?;
                                    }
                                    worker_engine
                                        .process_samples(format, input, sequence, conversion)
                                })() {
                                    Ok(converted) => converted,
                                    Err(error) => {
                                        failure = Some((error.code().into(), error.to_string()));
                                        return Err(AudioError::Processing(error.to_string()));
                                    }
                                };
                                worker_telemetry.processing_micros.fetch_add(
                                    started.elapsed().as_micros() as u64,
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
                                Ok(converted.samples)
                            },
                        );
                        match result {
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
                                worker_alive_flag.store(false, Ordering::Release);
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
                    worker_alive_flag.store(false, Ordering::Release);
                    report_message = Some("audio worker panicked".into());
                    worker_stop.store(true, Ordering::Release);
                }
                worker_alive_flag.store(false, Ordering::Release);
                if let Some(engine) = engine.take() {
                    let _ = worker_runtime.complete_worker(worker_generation, engine, failure);
                }
                if let Some(message) = report_message {
                    worker_report(message);
                }
            })
            .map_err(|error| error.to_string())?;

        let lease = match runtime.take_engine_for_worker() {
            Ok(lease) => lease,
            Err(error) => {
                drop(engine_tx);
                let _ = join.join();
                return Err(error.to_string().into());
            }
        };
        if let Err(error) = engine_tx.send(lease) {
            let (generation, engine) = error.0;
            let _ = runtime.complete_worker(generation, engine, None);
            let _ = join.join();
            return Err("model worker exited before receiving its engine"
                .to_owned()
                .into());
        }

        Ok(Self {
            stream: Some(stream),
            stop,
            worker_alive,
            join: Some(join),
            telemetry,
            input_device: input_name,
            output_device: output_name,
            route,
            session_id: SESSION_ID.fetch_add(1, Ordering::Relaxed).to_string(),
            sampler: AudioSampler::new(started),
        })
    }

    pub fn snapshot(&mut self) -> AudioTelemetry {
        let stats = &self.telemetry;
        let sample = self.sampler.sample(
            Instant::now(),
            WorkerCounters {
                input_frames: stats.input_frames.load(Ordering::Relaxed),
                output_frames: stats.output_frames.load(Ordering::Relaxed),
                processing_micros: stats.processing_micros.load(Ordering::Relaxed),
                processed_blocks: stats.processed_blocks.load(Ordering::Relaxed),
                processed_audio_micros: stats.processed_audio_micros.load(Ordering::Relaxed),
                failures: stats.failures.load(Ordering::Relaxed),
            },
            self.stream.as_ref().and_then(AudioStream::latency),
            self.route.render_format,
        );
        let stream_state = self
            .stream
            .as_ref()
            .map(|stream| format!("{:?}", stream.status().lifecycle))
            .unwrap_or_else(|| "Stopped".into());
        let worker_alive = self.worker_alive.load(Ordering::Acquire);
        let stream_running = self
            .stream
            .as_ref()
            .is_some_and(|stream| stream.status().lifecycle == StreamLifecycle::Running);
        let state = if !worker_alive {
            LifecycleState::Failed
        } else {
            self.stream
                .as_ref()
                .map(|stream| map_stream_state(stream.status().lifecycle))
                .unwrap_or(LifecycleState::Stopped)
        };
        AudioTelemetry {
            active: self.stream.is_some() && worker_alive && stream_running,
            state,
            input_device: Some(self.input_device.clone()),
            output_device: Some(self.output_device.clone()),
            session_id: Some(self.session_id.clone()),
            sample,
            stream_state,
            route: Some(self.route.clone()),
        }
    }

    /// Inspect health without stopping device callbacks or joining a thread.
    pub fn failure(&self) -> Option<String> {
        let worker_dead = !self.worker_alive.load(Ordering::Acquire);
        let stream_status = self.stream.as_ref().map(AudioStream::status);
        let stream_dead = stream_status
            .is_some_and(|status| !matches!(status.lifecycle, StreamLifecycle::Running));
        if !worker_dead && !stream_dead {
            return None;
        }
        let message = if worker_dead {
            "audio model worker exited unexpectedly".to_owned()
        } else {
            let detail = self
                .stream
                .as_ref()
                .map(AudioStream::take_errors)
                .into_iter()
                .flatten()
                .next();
            detail.unwrap_or_else(|| {
                let state = stream_status
                    .map(|status| format!("{:?}", status.lifecycle))
                    .unwrap_or_else(|| "unknown".into());
                format!("audio device stream stopped unexpectedly ({state})")
            })
        };
        Some(message)
    }
}

fn map_stream_state(state: vocal_audio::StreamLifecycle) -> LifecycleState {
    match state {
        vocal_audio::StreamLifecycle::Created => LifecycleState::Created,
        vocal_audio::StreamLifecycle::Starting => LifecycleState::Loading,
        vocal_audio::StreamLifecycle::Running => LifecycleState::Running,
        vocal_audio::StreamLifecycle::Stopping => LifecycleState::Stopping,
        vocal_audio::StreamLifecycle::Stopped => LifecycleState::Stopped,
        vocal_audio::StreamLifecycle::Failed => LifecycleState::Failed,
    }
}

impl Drop for AudioSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Stop device callbacks before waiting for the model worker. This
        // prevents a final callback burst from filling the SPSC rings while
        // the worker is unwinding and bounds shutdown work to the already
        // queued audio.
        self.stream.take();
        if let Some(join) = self.join.take() {
            // Joining is only valid from a different thread.
            if join.thread().id() != thread::current().id() {
                let _ = join.join();
            }
        }
    }
}
