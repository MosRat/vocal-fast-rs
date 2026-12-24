use super::{AppState, ModelCatalog, UiSnapshot};
use crate::config::GuiConfig;
use crate::error::{GuiError, GuiResult};
use crate::events::BackendEvent;
use crate::preparation::{PreparationKind, PreparationOperation, PreparationPhase};
use crate::snapshot::{BootPhase, TensorRtPipelinePhase, TensorRtPipelineStatus};
use crate::tensorrt::PrepareTensorRtRequest;
use std::time::Instant;
use vocal_runtime::RuntimeBackend;

impl AppState {
    pub fn scan_model_directory(&self, path: String) -> GuiResult<ModelCatalog> {
        let runtime = self.lock()?.runtime.clone();
        runtime.scan_model_directory(path).map_err(Into::into)
    }

    pub fn edit_model_metadata(
        &self,
        path: String,
        revision: String,
        edit: vocal_model::ModelMetadataEdit,
    ) -> GuiResult<vocal_model::ModelMetadataView> {
        let _operation = self.operation()?;
        let runtime = {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: "edit_model_metadata".into(),
                });
            }
            state.runtime.clone()
        };
        let result = runtime.edit_model_metadata(path, revision, edit)?;
        self.events
            .publish(BackendEvent::snapshot(self.snapshot()?));
        Ok(result)
    }

    pub fn prepare_tensorrt_pipeline(
        &self,
        request: PrepareTensorRtRequest,
    ) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        let runtime = {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: "prepare_tensorrt_pipeline".into(),
                });
            }
            state.runtime.clone()
        };
        let snapshot = runtime.snapshot()?;
        let (mut config, revision) = (snapshot.config, snapshot.config_revision);
        if revision != request.expected_revision {
            return Err(GuiError::ConfigConflict {
                expected: request.expected_revision,
                actual: revision,
            });
        }

        vocal_runtime::detect_processing_backends()
            .ensure_available(RuntimeBackend::TensorRtRtx)?;

        self.lock()?.pending_restore = None;
        let started = Instant::now();
        let progress = self.preparation.begin(PreparationKind::PrepareTensorRt);
        let prepared = self.prepare_pipeline(&config, request, &progress)?;
        let prepared_model_path = prepared.model_path.display().to_string();
        config.backend = RuntimeBackend::TensorRtRtx;
        config.tensorrt = prepared.config.clone();
        config.tensorrt.artifacts_path = Some(prepared.artifacts_path.display().to_string());
        config.tensorrt_artifacts_path = config.tensorrt.artifacts_path.clone();
        config.tensorrt_window_samples = config.tensorrt.window_samples;
        config.model_path = Some(prepared_model_path.clone());
        progress.report(
            PreparationPhase::LoadingEngine,
            "Applying the prepared pipeline to the idle engine",
        );
        let apply_result =
            runtime.apply_or_load_prepared_tensorrt_pipeline(prepared_model_path, config, revision);
        if let Err(error) = apply_result {
            let error = GuiError::idle_update(error);
            self.pipeline_failed(&error, started);
            progress.report(PreparationPhase::Failed, error.to_string());
            return Err(error);
        }
        progress.report(PreparationPhase::Ready, "TensorRT plans ready");
        self.pipeline_ready(&prepared, started, false)?;
        self.command_snapshot()
    }

    // Caller already owns the operation guard. Never reacquire it during Load.
    fn prepare_pipeline(
        &self,
        config: &GuiConfig,
        request: PrepareTensorRtRequest,
        progress: &PreparationOperation,
    ) -> GuiResult<crate::tensorrt::PreparedTensorRt> {
        self.set_tensorrt_pipeline(TensorRtPipelineStatus {
            phase: TensorRtPipelinePhase::CheckingCache,
            message: Some("Checking the TensorRT pipeline cache".into()),
            artifacts_path: None,
            cache_hit: false,
            elapsed_ms: 0,
        })?;
        let started = Instant::now();
        crate::tensorrt::prepare(config, request, progress, &|| {
            self.shutting_down
                .load(std::sync::atomic::Ordering::Acquire)
        })
        .map_err(|error| {
            let error = GuiError::idle_candidate(error);
            self.pipeline_failed(&error, started);
            progress.report(PreparationPhase::Failed, error.to_string());
            error
        })
    }

    fn pipeline_failed(&self, error: &GuiError, started: Instant) {
        let _ = self.set_tensorrt_pipeline(TensorRtPipelineStatus {
            phase: TensorRtPipelinePhase::Failed,
            message: Some(error.to_string()),
            artifacts_path: None,
            cache_hit: false,
            elapsed_ms: started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
        });
    }

    fn pipeline_ready(
        &self,
        prepared: &crate::tensorrt::PreparedTensorRt,
        started: Instant,
        publish: bool,
    ) -> GuiResult<()> {
        let elapsed_ms = started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        self.set_tensorrt_pipeline_inner(
            TensorRtPipelineStatus {
                phase: TensorRtPipelinePhase::Ready,
                message: Some(if prepared.cache_hit {
                    "TensorRT pipeline ready (cache hit)".into()
                } else {
                    "TensorRT pipeline ready".into()
                }),
                artifacts_path: Some(prepared.artifacts_path.display().to_string()),
                cache_hit: prepared.cache_hit,
                elapsed_ms,
            },
            publish,
        )
    }

    pub fn load_model(&self, path: String) -> GuiResult<UiSnapshot> {
        self.load_model_with_backend(path, None)
    }

    pub fn load_model_with_backend(
        &self,
        path: String,
        selection: Option<vocal_runtime::ModelBackendSelection>,
    ) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        self.lock()?.pending_restore = None;
        self.load_model_locked(path, selection)
    }

    /// Only the visible main window invokes this after subscribing and painting.
    /// Taking the request under the command lock prevents reloads and manual
    /// model actions from restoring an obsolete selection a second time.
    pub fn restore_saved_model(&self, expected_revision: u64) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        if self.startup.status()?.phase != BootPhase::Ready {
            return Err(GuiError::InvalidState {
                state: "startup_not_ready".into(),
                action: "restore_saved_model".into(),
            });
        }
        let (pending, runtime) = {
            let mut state = self.lock()?;
            (state.pending_restore.take(), state.runtime.clone())
        };
        let Some(pending) = pending else {
            return self.snapshot();
        };
        let actual = runtime.snapshot()?.config_revision;
        if expected_revision != actual || pending.revision != actual {
            return Err(GuiError::ConfigConflict {
                expected: expected_revision,
                actual,
            });
        }
        self.load_model_locked(pending.path, None)
    }

    fn load_model_locked(
        &self,
        path: String,
        selection: Option<vocal_runtime::ModelBackendSelection>,
    ) -> GuiResult<UiSnapshot> {
        let runtime = {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: "load_model".into(),
                });
            }
            state.runtime.clone()
        };
        let started = Instant::now();
        let progress = self.preparation.begin(PreparationKind::LoadModel);
        let result = (|| -> GuiResult<()> {
            let current = runtime.snapshot()?;
            let mut config = current.config;
            if let Some(selection) = selection.as_ref() {
                if current.config_revision != selection.expected_revision {
                    return Err(vocal_runtime::RuntimeError::ConfigConflict {
                        expected: selection.expected_revision,
                        actual: current.config_revision,
                    }
                    .into());
                }
                let catalog = vocal_runtime::detect_processing_backends();
                config.backend = if selection.automatic {
                    catalog.recommended
                } else {
                    selection.backend
                };
                catalog.ensure_available(config.backend)?;
                config.backend_auto = selection.automatic;
                config.tensorrt.artifacts_path = selection.artifacts_path.clone();
                config.tensorrt_artifacts_path = selection.artifacts_path.clone();
                if config.backend == RuntimeBackend::DirectMl {
                    config.directml_sources_path = selection.directml_sources_path.clone();
                    config.directml_device_id = selection.directml_device_id.clone();
                }
            }
            config.validate()?;
            let inspection = vocal_model::inspect_model_artifact(&path)?;
            if config.backend == RuntimeBackend::TensorRtRtx
                && inspection.components.automatic_tensor_rt
            {
                vocal_runtime::detect_processing_backends().ensure_available(config.backend)?;
                let prepared = self.prepare_pipeline(
                    &config,
                    PrepareTensorRtRequest {
                        expected_revision: current.config_revision,
                        model_path: Some(path.clone()),
                        hubert_source: None,
                        rmvpe_source: None,
                        cache_directory: None,
                    },
                    &progress,
                )?;
                config.tensorrt = prepared.config.clone();
                config.tensorrt_artifacts_path = config.tensorrt.artifacts_path.clone();
                config.tensorrt_window_samples = config.tensorrt.window_samples;
                progress.report(
                    PreparationPhase::LoadingEngine,
                    "Loading TensorRT plans, allocating GPU buffers and warming the engine",
                );
                if let Err(error) =
                    runtime.load_model_with_config(path, config, current.config_revision)
                {
                    let error = GuiError::from(error);
                    self.pipeline_failed(&error, started);
                    return Err(error);
                }
                self.pipeline_ready(&prepared, started, false)?;
            } else {
                progress.report(
                    PreparationPhase::LoadingEngine,
                    if config.backend == RuntimeBackend::RvcCpu {
                        "Preparing acoustic weights, compiling oneDNN FP32 operators and allocating CPU streaming buffers"
                    } else {
                        "Loading model weights and initializing the processing engine"
                    },
                );
                match selection {
                    Some(selection) => runtime.load_model_with_backend(path, selection)?,
                    None => runtime.load_model(path)?,
                };
            }
            progress.report(
                PreparationPhase::Ready,
                if self.preparation.snapshot().cache_hit {
                    "Model ready · reused cached plans"
                } else {
                    "Model ready"
                },
            );
            Ok(())
        })();
        match result {
            Ok(_) => {
                self.lock()?.last_error = None;
                self.command_snapshot()
            }
            Err(error) => {
                progress.report(PreparationPhase::Failed, error.to_string());
                self.fail(error.clone());
                Err(error)
            }
        }
    }

    pub fn unload_model(&self) -> GuiResult<UiSnapshot> {
        let _operation = self.operation()?;
        self.lock()?.pending_restore = None;
        let runtime = {
            let state = self.lock()?;
            if state.audio.is_some() {
                return Err(GuiError::InvalidState {
                    state: "audio_session_active".into(),
                    action: "unload_model".into(),
                });
            }
            state.runtime.clone()
        };
        runtime.unload_model()?;
        self.command_snapshot()
    }

    fn set_tensorrt_pipeline(&self, status: TensorRtPipelineStatus) -> GuiResult<()> {
        self.set_tensorrt_pipeline_inner(status, true)
    }

    fn set_tensorrt_pipeline_inner(
        &self,
        status: TensorRtPipelineStatus,
        publish: bool,
    ) -> GuiResult<()> {
        self.lock()?.tensorrt_pipeline = status;
        if publish {
            let snapshot = self.snapshot()?;
            self.events.publish(BackendEvent::snapshot(snapshot));
        }
        Ok(())
    }

    fn fail(&self, error: GuiError) {
        self.report(&error);
    }
}
