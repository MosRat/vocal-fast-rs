use super::{AppState, RuntimeState, UiSnapshot};
use crate::audio::{AudioSession, AudioTelemetry};
use crate::error::GuiResult;
use crate::events::{BackendEvent, ErrorReport};
use crate::snapshot::{UiBootStatus, UiEngineStatus, UiStatus};
use vocal_types::LifecycleState;

impl AppState {
    pub fn snapshot(&self) -> GuiResult<UiSnapshot> {
        let mut state = self.lock()?;
        if !state.reap_scheduled
            && let Some(message) = state.audio.as_ref().and_then(AudioSession::failure)
        {
            state.record_audio_failure(message)?;
            state.reap_scheduled = true;
            // Device and worker callbacks can call snapshot. Only the command
            // executor may detach and join a session, outside the state lock.
            let app = self.clone();
            tauri::async_runtime::spawn_blocking(move || drop(app.operation()));
        }
        state.snapshot()
    }

    pub fn attach_channel(
        &self,
        label: String,
        channel: tauri::ipc::Channel<BackendEvent>,
    ) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        self.events.attach(label, channel)?;
        let snapshot = self.snapshot()?;
        self.events
            .publish(BackendEvent::snapshot(snapshot.clone()));
        Ok(snapshot)
    }

    pub fn attach_boot_channel(
        &self,
        label: String,
        channel: tauri::ipc::Channel<BackendEvent>,
    ) -> GuiResult<UiBootStatus> {
        self.events.attach(label, channel)?;
        self.startup.status()
    }

    /// New windows can observe preparation even while the runtime actor is loading.
    pub fn attach_preparation_channel(
        &self,
        label: String,
        channel: tauri::ipc::Channel<BackendEvent>,
    ) -> GuiResult<crate::preparation::PreparationStatus> {
        self.events.attach(label, channel)?;
        Ok(self.preparation.snapshot())
    }
}

impl RuntimeState {
    fn snapshot(&mut self) -> GuiResult<UiSnapshot> {
        let runtime = self.runtime.snapshot()?;
        let audio = self
            .audio
            .as_mut()
            .map(AudioSession::snapshot)
            .unwrap_or_else(AudioTelemetry::stopped);
        let runtime_error = runtime.last_error.map(|error| ErrorReport {
            code: error.code,
            message: error.message,
            recoverable: true,
            details: None,
        });
        let engine = runtime.engine.map(UiEngineStatus::from);
        Ok(UiSnapshot {
            boot: self.startup.status()?,
            lifecycle: runtime.lifecycle,
            status: UiStatus {
                session: runtime.lifecycle,
                model: if runtime.model.is_some() {
                    LifecycleState::Ready
                } else {
                    LifecycleState::Created
                },
                engine: engine
                    .as_ref()
                    .map(|engine| engine.state)
                    .unwrap_or(LifecycleState::Created),
                audio: audio.state,
            },
            config: runtime.config,
            config_revision: runtime.config_revision,
            last_config_update: runtime.last_config_update,
            model: runtime.model,
            engine,
            last_error: self.last_error.clone().or(runtime_error),
            audio,
            tensorrt_pipeline: self.tensorrt_pipeline.clone(),
            preparation: self.preparation.snapshot(),
            model_restore_pending: self.pending_restore.is_some(),
        })
    }
}
