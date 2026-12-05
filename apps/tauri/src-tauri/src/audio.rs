use serde::Serialize;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(test)]
use std::thread::{self, JoinHandle};
use vocal_audio::{RealtimeBufferConfig, StreamConfig, StreamLifecycle};
use vocal_runtime::audio_host::{
    AudioRouteInfo, AudioStartError, AudioStream, OpenedAudioGraph, open_audio_stream,
};
use vocal_runtime::{RuntimeConfig, RuntimeContext};
use vocal_session::{AudioSample, ProcessingSession, SessionControls, WorkerThreadSetup};
use vocal_types::LifecycleState;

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

pub struct AudioSession {
    stream: Option<AudioStream>,
    session: Option<ProcessingSession>,
    controls: SessionControls,
    input_device: String,
    output_device: String,
    route: AudioRouteInfo,
    #[cfg(test)]
    failed_test_worker: Option<(Arc<AtomicBool>, JoinHandle<()>)>,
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
            session: None,
            controls: SessionControls::default(),
            input_device: String::new(),
            output_device: String::new(),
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
            failed_test_worker: Some((stop, join)),
        }
    }

    pub fn start(
        config: &RuntimeConfig,
        runtime: RuntimeContext,
        report: Arc<dyn Fn(String) + Send + Sync>,
    ) -> Result<Self, AudioStartError> {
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
            worker,
            input_name,
            output_name,
            mut route,
        } = open_audio_stream(config, stream_config, queues, Arc::clone(&report))?;

        let controls = SessionControls::new(config.conversion)
            .map_err(|error| AudioStartError::from(error.to_string()))?;

        #[cfg(windows)]
        let worker_setup: Option<WorkerThreadSetup> = Some(Box::new(|worker| {
            Box::new(worker.register_mmcss("Pro Audio"))
        }));
        #[cfg(not(windows))]
        let worker_setup: Option<WorkerThreadSetup> = None;

        let session = ProcessingSession::start_with_worker_io(
            runtime,
            worker,
            config.input_format,
            config.output_format,
            buffering,
            controls.clone(),
            "vocal-gui-model-worker".into(),
            Some(report),
            worker_setup,
        )
        .map_err(|error| AudioStartError::from(error.to_string()))?;

        let metadata = session.metadata();
        route.conversion_delay_micros = metadata.conversion_delay_micros;
        route.processing_batch_frames = metadata.processing_batch_frames;
        route.playback_prefill_micros = metadata.playback_prefill_micros;

        Ok(Self {
            stream: Some(stream),
            session: Some(session),
            controls,
            input_device: input_name,
            output_device: output_name,
            route,
            #[cfg(test)]
            failed_test_worker: None,
        })
    }

    pub fn controls(&self) -> &SessionControls {
        &self.controls
    }

    pub fn snapshot(&mut self) -> AudioTelemetry {
        let latency = self.stream.as_ref().and_then(AudioStream::latency);
        let sample = self
            .session
            .as_mut()
            .and_then(|session| session.sample_telemetry(latency));
        let stream_state = self
            .stream
            .as_ref()
            .map(|stream| format!("{:?}", stream.status().lifecycle))
            .unwrap_or_else(|| "Stopped".into());
        let worker_alive = self
            .session
            .as_ref()
            .is_some_and(ProcessingSession::is_alive);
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
        let session_id = self
            .session
            .as_ref()
            .map(|session| session.metadata().session_id.clone())
            .unwrap_or_default();
        AudioTelemetry {
            active: self.stream.is_some() && worker_alive && stream_running,
            state,
            input_device: Some(self.input_device.clone()),
            output_device: Some(self.output_device.clone()),
            session_id: Some(session_id),
            sample,
            stream_state,
            route: Some(self.route.clone()),
        }
    }

    /// Inspect health without stopping device callbacks or joining a thread.
    pub fn failure(&self) -> Option<String> {
        let worker_dead = self
            .session
            .as_ref()
            .is_none_or(|session| !session.is_alive());
        let stream_status = self.stream.as_ref().map(AudioStream::status);
        let stream_dead = stream_status
            .is_some_and(|status| !matches!(status.lifecycle, StreamLifecycle::Running));
        if !worker_dead && !stream_dead {
            return None;
        }
        let message = if worker_dead {
            self.session
                .as_ref()
                .and_then(ProcessingSession::failure)
                .unwrap_or_else(|| "audio model worker exited unexpectedly".to_owned())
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
        if let Some(session) = self.session.as_ref() {
            session.signal_stop();
        }
        // Stop device callbacks before waiting for the model worker. This
        // prevents a final callback burst from filling the SPSC rings while
        // the worker is unwinding and bounds shutdown work to the already
        // queued audio.
        self.stream.take();
        self.session.take();
        #[cfg(test)]
        if let Some((stop, join)) = self.failed_test_worker.take() {
            stop.store(true, Ordering::Release);
            if join.thread().id() != thread::current().id() {
                let _ = join.join();
            }
        }
    }
}
