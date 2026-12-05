use super::{AppState, UiSnapshot};
use crate::audio::AudioSession;
use crate::error::{GuiError, GuiResult};
use crate::events::{BackendEvent, ErrorReport};
use crate::snapshot::BootPhase;
use std::sync::Arc;
use vocal_runtime::audio_host::AudioDeviceCatalog;
use vocal_types::{AudioChunk, AudioFormat, LifecycleState};

impl AppState {
    pub fn list_audio_devices(&self) -> GuiResult<AudioDeviceCatalog> {
        vocal_runtime::audio_host::enumerate_devices().map_err(GuiError::AudioDiscovery)
    }

    pub fn start(&self) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        let runtime = {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: "start".into(),
                });
            }
            state.runtime.clone()
        };
        let config = runtime.config()?;
        runtime.start_processing()?;
        let reporter: Arc<dyn Fn(String) + Send + Sync> = Arc::new({
            let state = self.clone();
            move |message| state.report(&GuiError::Audio(message))
        });
        let session = match AudioSession::start(&config, runtime.clone(), reporter) {
            Ok(session) => session,
            Err(error) => {
                let _ = runtime.abort_processing_start();
                return Err(GuiError::AudioStartup(error));
            }
        };
        {
            let mut state = self.lock()?;
            state.audio = Some(session);
            state.last_error = None;
        }
        let snapshot = self.snapshot()?;
        self.events
            .publish(BackendEvent::snapshot(snapshot.clone()));
        Ok(snapshot)
    }

    pub fn stop(&self) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        let session = {
            let mut state = self.lock()?;
            state.audio.take()
        };
        drop(session);
        let runtime = self.lock()?.runtime.clone();
        if runtime.snapshot()?.lifecycle == LifecycleState::Running {
            runtime.stop_processing()?;
        }
        let snapshot = self.snapshot()?;
        self.events
            .publish(BackendEvent::snapshot(snapshot.clone()));
        Ok(snapshot)
    }

    /// Stop the audio adapter and mark the application as shutting down. This
    /// is shared by the tray Quit action and native close handling so every
    /// exit path releases the audio worker before the process terminates.
    pub fn shutdown(&self) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        self.set_boot_phase(BootPhase::ShuttingDown, None)?;
        let session = {
            let mut state = self.lock()?;
            state.pending_restore = None;
            state.audio.take()
        };
        drop(session);
        let runtime = self.lock()?.runtime.clone();
        if runtime.snapshot()?.lifecycle == LifecycleState::Running {
            runtime.stop_processing()?;
        }
        let snapshot = self.snapshot()?;
        self.events
            .publish(BackendEvent::snapshot(snapshot.clone()));
        Ok(snapshot)
    }

    pub fn process(
        &self,
        samples: Vec<f32>,
        format: AudioFormat,
        sequence: u64,
    ) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        let runtime = {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: "process_block".into(),
                });
            }
            state.runtime.clone()
        };
        runtime.process(&AudioChunk {
            format,
            samples,
            sequence,
        })?;
        let snapshot = self.snapshot()?;
        self.events
            .publish(BackendEvent::snapshot(snapshot.clone()));
        Ok(snapshot)
    }

    pub fn clear_error(&self) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        let session = {
            let mut state = self.lock()?;
            state.audio.take()
        };
        drop(session);
        let runtime = self.lock()?.runtime.clone();
        runtime.clear_error()?;
        self.lock()?.last_error = None;
        let snapshot = self.snapshot()?;
        self.events
            .publish(BackendEvent::snapshot(snapshot.clone()));
        Ok(snapshot)
    }

    pub fn report(&self, error: &GuiError) {
        let runtime = self.lock().ok().map(|mut state| {
            state.last_error = Some(ErrorReport::from_error(error));
            state.runtime.clone()
        });
        if let Some(runtime) = runtime.as_ref()
            && matches!(
                error,
                GuiError::Engine(_) | GuiError::Audio(_) | GuiError::Internal(_)
            )
        {
            let _ = runtime.report_failure(error.code(), error.to_string());
        }
        let snapshot = self.snapshot().ok();
        self.events
            .publish(BackendEvent::error(ErrorReport::from_error(error)));
        if let Some(snapshot) = snapshot {
            self.events.publish(BackendEvent::snapshot(snapshot));
        }
    }
}
