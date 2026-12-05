use crate::audio::AudioSession;
use crate::config::GuiConfig;
use crate::error::{GuiError, GuiResult};
use crate::events::{BackendEvent, ErrorReport, EventSink};
use crate::preparation::PreparationTracker;
use crate::snapshot::TensorRtPipelineStatus;
use crate::startup::StartupTracker;
use std::sync::{Arc, Mutex};
use vocal_runtime::RuntimeContext;
use vocal_types::LifecycleState;

mod boot;
mod config_sync;
mod lifecycle;
mod models;
mod snapshot;
#[cfg(test)]
mod tests;

pub use crate::snapshot::UiSnapshot;
pub use vocal_runtime::ModelCatalog;

struct RuntimeState {
    runtime: RuntimeContext,
    audio: Option<AudioSession>,
    reap_scheduled: bool,
    last_error: Option<ErrorReport>,
    startup: Arc<StartupTracker>,
    pending_restore: Option<PendingModelRestore>,
    tensorrt_pipeline: TensorRtPipelineStatus,
    preparation: Arc<PreparationTracker>,
}

struct PendingModelRestore {
    path: String,
    revision: u64,
}

#[derive(Clone)]
pub struct AppState {
    inner: Arc<Mutex<RuntimeState>>,
    command_lock: Arc<Mutex<()>>,
    pub events: Arc<EventSink>,
    preparation: Arc<PreparationTracker>,
    startup: Arc<StartupTracker>,
    pub model_library: vocal_runtime::model_library::ModelLibrary,
    pub model_dependencies: vocal_runtime::model_library::DependencyManager,
}

impl AppState {
    pub fn new(config: GuiConfig) -> Self {
        let runtime =
            RuntimeContext::new(config).expect("default runtime configuration must validate");
        let events = Arc::new(EventSink::default());
        let preparation = Arc::new(PreparationTracker::new(events.clone()));
        let startup = Arc::new(StartupTracker::default());
        let library_events = events.clone();
        let model_library = vocal_runtime::model_library::ModelLibrary::new(move |status| {
            library_events.publish(BackendEvent::model_import(status))
        });
        let dependency_events = events.clone();
        let model_dependencies =
            vocal_runtime::model_library::DependencyManager::new(move |status| {
                dependency_events.publish(BackendEvent::model_dependency(status))
            });
        Self {
            inner: Arc::new(Mutex::new(RuntimeState {
                runtime,
                audio: None,
                reap_scheduled: false,
                last_error: None,
                startup: startup.clone(),
                pending_restore: None,
                tensorrt_pipeline: TensorRtPipelineStatus::default(),
                preparation: preparation.clone(),
            })),
            command_lock: Arc::new(Mutex::new(())),
            events,
            preparation,
            startup,
            model_library,
            model_dependencies,
        }
    }

    fn operation(&self) -> GuiResult<std::sync::MutexGuard<'_, ()>> {
        let guard = self
            .command_lock
            .lock()
            .map_err(|_| GuiError::Internal("application command lock poisoned".into()))?;
        let mut state = self.lock()?;
        let session = if let Some(message) = state.audio.as_ref().and_then(AudioSession::failure) {
            state.record_audio_failure(message)?;
            state.audio.take()
        } else {
            None
        };
        state.reap_scheduled = false;
        drop(state);
        drop(session);
        Ok(guard)
    }

    fn lock(&self) -> GuiResult<std::sync::MutexGuard<'_, RuntimeState>> {
        self.inner
            .lock()
            .map_err(|_| GuiError::Internal("application state lock poisoned".into()))
    }
}

impl RuntimeState {
    fn record_audio_failure(&mut self, message: String) -> GuiResult<()> {
        if self.runtime.snapshot()?.lifecycle != LifecycleState::Failed {
            self.runtime
                .report_failure("audio.session", message.clone())?;
            self.last_error = Some(ErrorReport {
                code: "audio_session".into(),
                message,
                recoverable: true,
                details: None,
            });
        }
        Ok(())
    }
}
