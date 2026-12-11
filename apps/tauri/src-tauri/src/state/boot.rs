use super::{AppState, PendingModelRestore};
use crate::error::{GuiError, GuiResult};
use crate::events::{BackendEvent, ErrorReport};
use crate::snapshot::{BootPhase, UiBootStatus};
use crate::startup::StartupResources;

impl AppState {
    pub fn initialize_processing_backend(
        &self,
        catalog: vocal_runtime::ProcessingBackendCatalog,
    ) -> GuiResult<Option<String>> {
        let runtime = self.lock()?.runtime.clone();
        let notice = runtime.initialize_processing_backend_with_catalog(catalog)?;
        if let Some(message) = &notice {
            tracing::warn!(target: "vocal.gui", %message, "processing backend fallback");
        }
        Ok(notice)
    }

    pub fn set_boot_phase(
        &self,
        phase: BootPhase,
        message: Option<String>,
    ) -> GuiResult<UiBootStatus> {
        let status = self.startup.set(phase, message)?;
        self.events.publish(BackendEvent::boot(status.clone()));
        Ok(status)
    }

    pub fn startup_resources(&self) -> Option<StartupResources> {
        self.startup.resources()
    }

    pub fn boot_status(&self) -> GuiResult<UiBootStatus> {
        self.startup.status()
    }

    pub fn finish_startup(&self, resources: StartupResources) -> GuiResult<()> {
        let _operation = self.operation()?;
        if self.boot_status()?.phase == BootPhase::ShuttingDown {
            return Err(GuiError::InvalidState {
                state: "shutting_down".into(),
                action: "finish_startup".into(),
            });
        }
        let runtime = self.lock()?.runtime.clone();
        let revision = runtime.snapshot()?.config_revision;
        let pending = resources
            .saved_model
            .as_ref()
            .map(|model| PendingModelRestore {
                path: model.path.clone(),
                revision,
            });
        let notice = (!resources.notices.is_empty()).then(|| resources.notices.join("\n"));
        self.startup.finish(resources)?;
        self.lock()?.pending_restore = pending;
        self.set_boot_phase(BootPhase::Ready, notice)?;
        self.events
            .publish(BackendEvent::snapshot(self.snapshot()?));
        Ok(())
    }

    pub fn fail_boot(&self, error: &GuiError) {
        if self
            .set_boot_phase(BootPhase::Failed, Some(error.to_string()))
            .is_err()
        {
            return;
        }
        if let Ok(mut state) = self.inner.lock() {
            state.last_error = Some(ErrorReport::from_error(error));
        }
        self.events
            .publish(BackendEvent::error(ErrorReport::from_error(error)));
        if let Ok(snapshot) = self.snapshot() {
            self.events.publish(BackendEvent::snapshot(snapshot));
        }
    }
}
