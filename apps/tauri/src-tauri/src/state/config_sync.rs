use super::{AppState, UiSnapshot};
use crate::config::{ConfigStore, GuiConfig};
use crate::error::{GuiError, GuiResult};
use crate::events::BackendEvent;
use crate::preparation::{PreparationKind, PreparationPhase};
use vocal_runtime::RuntimeContext;
use vocal_types::LifecycleState;

impl AppState {
    pub fn set_config_store(&self, store: ConfigStore) -> GuiResult<()> {
        let runtime = self.lock()?.runtime.clone();
        runtime.set_config_store(store.runtime_store())?;
        Ok(())
    }

    pub fn set_default_tensorrt_cache_directory(&self, path: std::path::PathBuf) -> GuiResult<()> {
        let runtime = self.lock()?.runtime.clone();
        let snapshot = runtime.snapshot()?;
        if snapshot.config.tensorrt.cache_directory.is_some() {
            return Ok(());
        }
        let mut config = snapshot.config;
        config.tensorrt.cache_directory = Some(path.display().to_string());
        runtime.update_config(config, snapshot.config_revision)?;
        Ok(())
    }

    /// Serialize external routing mutations with session Start and config
    /// autosave. The callback never runs in a device or inference callback.
    pub(crate) fn with_idle_routing<T>(
        &self,
        expected_revision: u64,
        action: &str,
        work: impl FnOnce(&RuntimeContext, GuiConfig) -> GuiResult<T>,
    ) -> GuiResult<T> {
        let _operation = self.operation()?;
        let runtime = {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: action.into(),
                });
            }
            state.runtime.clone()
        };
        let snapshot = runtime.snapshot()?;
        if matches!(
            snapshot.lifecycle,
            LifecycleState::Running | LifecycleState::Loading | LifecycleState::Stopping
        ) {
            return Err(GuiError::InvalidState {
                state: format!("{:?}", snapshot.lifecycle),
                action: action.into(),
            });
        }
        if snapshot.config_revision != expected_revision {
            return Err(GuiError::ConfigConflict {
                expected: expected_revision,
                actual: snapshot.config_revision,
            });
        }
        let result = work(&runtime, snapshot.config);
        if result.is_ok() && runtime.snapshot()?.config_revision != expected_revision {
            let mut state = self.lock()?;
            state.pending_restore = None;
            state.last_error = None;
        }
        if let Ok(snapshot) = self.snapshot() {
            self.events.publish(BackendEvent::snapshot(snapshot));
        }
        result
    }

    pub fn update_config(
        &self,
        config: GuiConfig,
        expected_revision: u64,
    ) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: "update_config".into(),
                });
            }
        }
        let runtime = self.lock()?.runtime.clone();
        let progress = self.preparation.begin(PreparationKind::UpdateConfig);
        progress.report(
            PreparationPhase::LoadingEngine,
            "Applying configuration and updating the idle engine",
        );
        if let Err(error) = runtime.update_config(config, expected_revision) {
            progress.report(PreparationPhase::Failed, error.to_string());
            // A failed candidate leaves the active engine/configuration intact;
            // reporting it must not mark that engine as a runtime failure.
            return Err(GuiError::idle_update(error));
        }
        progress.report(PreparationPhase::Ready, "Configuration saved");
        {
            let mut state = self.lock()?;
            state.pending_restore = None;
            state.last_error = None;
        }
        self.command_snapshot()
    }

    /// Update voice conversion parameters while an audio session is running or
    /// idle. Active workers pick up the new controls lock-free before their
    /// next inference batch.
    pub fn update_live_conversion(
        &self,
        conversion: vocal_types::ConversionConfig,
        expected_revision: u64,
    ) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        let (runtime, controls) = {
            let state = self.lock()?;
            (
                state.runtime.clone(),
                state.audio.as_ref().map(|audio| audio.controls().clone()),
            )
        };
        if let Err(error) = runtime.update_live_conversion(conversion, expected_revision) {
            return Err(GuiError::idle_update(error));
        }
        if let Some(controls) = controls {
            let _ = controls.set(conversion);
        }
        {
            let mut state = self.lock()?;
            state.last_error = None;
        }
        self.command_snapshot()
    }

    /// Unlock automatic pitch matching on the active worker (or idle resident
    /// engine) so the next voiced frames recalibrate without interrupting audio.
    pub fn recalibrate_pitch(&self) -> GuiResult<()> {
        let (runtime, controls) = {
            let state = self.lock()?;
            (
                state.runtime.clone(),
                state.audio.as_ref().map(|audio| audio.controls().clone()),
            )
        };
        if let Some(controls) = controls {
            controls.request_pitch_recalibration();
        }
        runtime.recalibrate_pitch().map_err(GuiError::from)
    }
}
