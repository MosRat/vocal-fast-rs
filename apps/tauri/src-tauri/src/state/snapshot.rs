use super::{AppState, UiSnapshot};
use crate::audio::{AudioSession, AudioTelemetry};
use crate::error::GuiResult;
use crate::events::{BackendEvent, ErrorReport};
use crate::snapshot::{UiBootStatus, UiEngineStatus, UiStatus};
use vocal_types::LifecycleState;

impl AppState {
    pub fn snapshot(&self) -> GuiResult<UiSnapshot> {
        let pending_failure = {
            let mut state = self.lock()?;
            if !state.reap_scheduled
                && let Some(message) = state.audio.as_ref().and_then(AudioSession::failure)
            {
                state.reap_scheduled = true;
                Some(message)
            } else {
                None
            }
        };
        if let Some(message) = pending_failure {
            self.record_audio_failure(message)?;
            // Device and worker callbacks can call snapshot. Only the command
            // executor may detach and join a session, outside the state lock.
            let app = self.clone();
            tauri::async_runtime::spawn_blocking(move || drop(app.operation()));
        }
        let (runtime_ctx, audio, last_error, tensorrt_pipeline, model_restore_pending) = {
            let mut state = self.lock()?;
            let audio = state
                .audio
                .as_mut()
                .map(AudioSession::snapshot)
                .unwrap_or_else(AudioTelemetry::stopped);
            (
                state.runtime.clone(),
                audio,
                state.last_error.clone(),
                state.tensorrt_pipeline.clone(),
                state.pending_restore.is_some(),
            )
        };
        let runtime = runtime_ctx.snapshot()?;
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
            last_error: last_error.or(runtime_error),
            audio,
            tensorrt_pipeline,
            preparation: self.preparation.snapshot(),
            model_restore_pending,
        })
    }

    pub fn attach_channel(
        &self,
        label: String,
        channel: tauri::ipc::Channel<BackendEvent>,
    ) -> GuiResult<UiSnapshot> {
        self.events.attach(label, channel)?;
        self.snapshot()
    }

    pub fn for_window(&self, label: &str) -> Self {
        let mut app = self.clone();
        // A reload replaces the channel, so match the subscription at
        // dispatch time, not a later window with the same label.
        app.reply_to = self.events.subscriber_id(label);
        app
    }

    pub(super) fn command_snapshot(&self) -> GuiResult<UiSnapshot> {
        let snapshot = self.snapshot()?;
        if let Err(error) = self
            .events
            .send_except(BackendEvent::snapshot(snapshot.clone()), self.reply_to)
        {
            tracing::debug!(%error,"could not deliver command snapshot");
        }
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
