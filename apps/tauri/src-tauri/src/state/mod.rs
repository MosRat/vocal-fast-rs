use crate::audio::AudioSession;
use crate::config::GuiConfig;
use crate::error::{GuiError, GuiResult};
use crate::events::{BackendEvent, ErrorReport, EventSink};
use crate::preparation::PreparationTracker;
use crate::snapshot::TensorRtPipelineStatus;
use crate::startup::StartupTracker;
use std::sync::{Arc, Mutex, atomic::AtomicBool};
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
    pending_restore: Option<PendingModelRestore>,
    tensorrt_pipeline: TensorRtPipelineStatus,
}

struct PendingModelRestore {
    path: String,
    revision: u64,
}

#[derive(Clone)]
pub struct AppState {
    inner: Arc<Mutex<RuntimeState>>,
    command_lock: Arc<Mutex<()>>,
    shutting_down: Arc<AtomicBool>,
    reply_to: Option<u64>,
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
                pending_restore: None,
                tensorrt_pipeline: TensorRtPipelineStatus::default(),
            })),
            reply_to: None,
            command_lock: Arc::new(Mutex::new(())),
            shutting_down: Arc::new(AtomicBool::new(false)),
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
        let (failure, session) = {
            let mut state = self.lock()?;
            let failure = state.audio.as_ref().and_then(AudioSession::failure);
            let session = if failure.is_some() {
                state.audio.take()
            } else {
                None
            };
            state.reap_scheduled = false;
            (failure, session)
        };
        if let Some(message) = failure {
            self.record_audio_failure(message)?;
        }
        drop(session);
        Ok(guard)
    }

    pub(super) fn record_audio_failure(&self, message: String) -> GuiResult<()> {
        // Clone runtime and drop `self.inner` before talking to the runtime
        // control actor so concurrent `get_snapshot()` calls never stall.
        let runtime = self.lock()?.runtime.clone();
        if runtime.snapshot()?.lifecycle != LifecycleState::Failed {
            runtime.report_failure("audio.session", message.clone())?;
            self.lock()?.last_error = Some(ErrorReport {
                code: "audio_session".into(),
                message,
                recoverable: true,
                details: None,
            });
        }
        Ok(())
    }

    fn lock(&self) -> GuiResult<std::sync::MutexGuard<'_, RuntimeState>> {
        self.inner
            .lock()
            .map_err(|_| GuiError::Internal("application state lock poisoned".into()))
    }
}
