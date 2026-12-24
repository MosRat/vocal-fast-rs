mod catalog;
mod engine;
use catalog::scan_model_directory_impl;
use engine::{create_runtime_engine, engine_reload_config};
use std::{path::Path, sync::Arc};

use serde::Serialize;
use vocal_engine::{EngineStatus, InferenceEngine};
use vocal_model::{ModelArtifactKind, ModelLoader, RvcModelManifest, resolve_model_path};
use vocal_types::{AudioChunk, LatencyMetrics, LifecycleState, ModelDescriptor};

use crate::{
    ConfigUpdateKind, RuntimeBackend, RuntimeConfig, classify_config_change,
    error::{RuntimeError, RuntimeResult},
};

fn reconcile_model_retrieval(
    config: &mut RuntimeConfig,
    engine: Option<&dyn InferenceEngine>,
    artifact_has_index: bool,
) -> RuntimeResult<()> {
    // Explicit DirectML sources may select a different Synth than the outer voice.
    let supports = engine.map_or(artifact_has_index, |e| e.supports_retrieval_ratio());
    if !supports && config.conversion.index_ratio > 0. {
        tracing::warn!(
            previous_ratio = config.conversion.index_ratio,
            "resetting index_ratio because the model has no active retrieval index"
        );
        config.conversion.index_ratio = 0.;
    }
    if let Some(engine) = engine {
        engine.validate_config(config.conversion)?;
    }
    Ok(())
}

#[test]
fn directml_engine_capability_overrides_indexless_outer_artifact() {
    let mut config = RuntimeConfig {
        backend: RuntimeBackend::DirectMl,
        ..RuntimeConfig::default()
    };
    config.conversion.index_ratio = 0.5;
    struct IndexedSynth;
    impl InferenceEngine for IndexedSynth {
        fn supports_retrieval_ratio(&self) -> bool {
            true
        }
        fn process(
            &mut self,
            _: &AudioChunk,
            _: vocal_types::ConversionConfig,
        ) -> Result<AudioChunk, vocal_engine::EngineError> {
            unreachable!()
        }
        fn metrics(&self) -> LatencyMetrics {
            LatencyMetrics::default()
        }
    }
    let engine = IndexedSynth;
    reconcile_model_retrieval(&mut config, Some(&engine), false).unwrap();
    assert_eq!(config.conversion.index_ratio, 0.5);
}

const MAX_CONTROL_BLOCK_SAMPLES: usize = 1_048_576;

#[cfg(test)]
#[path = "idle_reload_tests.rs"]
mod idle_reload_tests;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSummary {
    pub id: String,
    pub display_name: String,
    pub architecture: String,
    pub version: String,
    pub sample_rate: u32,
    pub feature_dims: usize,
    pub uses_f0: bool,
}

impl From<&RvcModelManifest> for ModelSummary {
    fn from(manifest: &RvcModelManifest) -> Self {
        Self {
            id: manifest.id.clone(),
            display_name: manifest.display_name.clone(),
            architecture: manifest.architecture.clone(),
            version: manifest.version.clone(),
            sample_rate: manifest.sample_rate,
            feature_dims: manifest.feature_dims(),
            uses_f0: manifest.uses_f0(),
        }
    }
}

impl ModelSummary {
    fn from_descriptor(descriptor: &ModelDescriptor) -> Self {
        Self {
            id: descriptor.id.clone(),
            display_name: descriptor.display_name.clone(),
            architecture: descriptor.architecture.clone(),
            version: descriptor.version.clone(),
            sample_rate: descriptor.sample_rate,
            feature_dims: vocal_model::RvcVersion::from_labels(
                &descriptor.version,
                &descriptor.architecture,
            )
            .map(|version| version.feature_width())
            .unwrap_or(0),
            uses_f0: true,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCatalogEntry {
    pub path: String,
    pub kind: ModelArtifactKind,
    pub size_bytes: u64,
    pub modified_at_ms: u64,
    pub components: vocal_model::ModelComponents,
    #[serde(flatten)]
    pub model: ModelSummary,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCatalogIssue {
    pub path: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCatalog {
    pub root: String,
    pub entries: Vec<ModelCatalogEntry>,
    pub issues: Vec<ModelCatalogIssue>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeMetrics {
    pub input_frames: u64,
    pub processing_micros: u64,
    pub output_frames: u64,
}

impl From<LatencyMetrics> for RuntimeMetrics {
    fn from(metrics: LatencyMetrics) -> Self {
        Self {
            input_frames: metrics.input_frames,
            processing_micros: metrics.processing_micros,
            output_frames: metrics.output_frames,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeEngineStatus {
    pub state: LifecycleState,
    pub processed_chunks: u64,
    pub failures: u64,
    pub last_error: Option<String>,
    pub supports_retrieval: bool,
}

impl From<EngineStatus> for RuntimeEngineStatus {
    fn from(status: EngineStatus) -> Self {
        Self {
            state: status.state,
            processed_chunks: status.processed_chunks,
            failures: status.failures,
            last_error: status.last_error,
            supports_retrieval: true,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeSnapshot {
    pub lifecycle: LifecycleState,
    pub config: RuntimeConfig,
    pub config_revision: u64,
    pub last_config_update: ConfigUpdateKind,
    pub model: Option<ModelSummary>,
    pub metrics: RuntimeMetrics,
    pub engine: Option<RuntimeEngineStatus>,
    pub last_error: Option<RuntimeErrorInfo>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeErrorInfo {
    pub code: String,
    pub message: String,
}

struct RuntimeInner {
    lifecycle: LifecycleState,
    config: RuntimeConfig,
    config_revision: u64,
    last_config_update: ConfigUpdateKind,
    model: Option<ModelSummary>,
    descriptor: Option<ModelDescriptor>,
    /// Canonical path of the currently loaded model artifact.
    /// `RuntimeConfig::model_path` is the persisted selection and may point
    /// at a pending replacement, so it must not be used to decide whether an
    /// existing TensorRT engine is compatible with newly published plans.
    loaded_model_path: Option<String>,
    /// Whether the loaded model uses the canonical `rvc-synth-v1` schema.
    /// Avoiding a retained `Arc<ModelPackage>` prevents pinning 150-500+ MiB
    /// of duplicate weights and raw FAISS bytes in host RAM for the lifetime
    /// of the session.
    model_is_canonical_rvc: bool,
    /// The control actor owns this engine while no audio model worker is
    /// running. During an active stream ownership moves to that worker.
    engine: Option<Box<dyn InferenceEngine>>,
    /// Configuration actually applied to the resident engine. Saved plan/model
    /// selections may be pending and must not become the reload baseline.
    engine_config: Option<RuntimeConfig>,
    /// Whether the active or worker-leased engine supports nonzero `index_ratio`.
    engine_supports_retrieval: bool,
    worker_status: Option<EngineStatus>,
    worker_generation: u64,
    worker_active: bool,
    metrics: LatencyMetrics,
    last_error: Option<RuntimeErrorInfo>,
    config_store: Option<crate::ConfigStore>,
    /// Heavy operations may free gigabytes on this long-lived actor. Collect
    /// only after the command and its candidate temporaries have been dropped.
    collect_memory: bool,
}

type RuntimeCommand = Box<dyn FnOnce(&mut RuntimeInner) + Send + 'static>;

struct ActorThread(Option<std::thread::JoinHandle<()>>);

impl Drop for ActorThread {
    fn drop(&mut self) {
        if let Some(thread) = self.0.take()
            && thread.thread().id() != std::thread::current().id()
        {
            let _ = thread.join();
        }
    }
}

struct ActorAliveGuard(Arc<std::sync::atomic::AtomicBool>);

impl Drop for ActorAliveGuard {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Thread-safe handle for the runtime control actor.
///
/// Calls enqueue bounded commands and wait for a typed reply. The actor is the
/// only owner of mutable lifecycle state; no controller shares an engine
/// reference across threads.
#[derive(Clone)]
pub struct RuntimeContext {
    control: std::sync::mpsc::SyncSender<RuntimeCommand>,
    /// Lock-free / non-blocking snapshot cache published by the control actor
    /// after every state mutation so UI polls never stall behind multi-second
    /// model loads or backend compilations.
    snapshot_cache: Arc<std::sync::RwLock<Arc<RuntimeSnapshot>>>,
    /// Cleared automatically when the control actor exits or panics so
    /// non-blocking `snapshot()` calls still report `ControlClosed`.
    actor_alive: Arc<std::sync::atomic::AtomicBool>,
    // Field order closes the last sender before joining its receiver.
    _actor: Arc<ActorThread>,
}

impl RuntimeContext {
    const CONTROL_CAPACITY: usize = 64;

    pub fn new(config: RuntimeConfig) -> RuntimeResult<Self> {
        config.validate()?;
        let (control, commands) = std::sync::mpsc::sync_channel(Self::CONTROL_CAPACITY);
        let mut state = RuntimeInner {
            lifecycle: LifecycleState::Created,
            config,
            config_revision: 0,
            last_config_update: ConfigUpdateKind::Unchanged,
            model: None,
            descriptor: None,
            loaded_model_path: None,
            model_is_canonical_rvc: false,
            engine: None,
            engine_config: None,
            engine_supports_retrieval: true,
            worker_status: None,
            worker_generation: 0,
            worker_active: false,
            metrics: LatencyMetrics::default(),
            last_error: None,
            config_store: None,
            collect_memory: false,
        };
        let snapshot_cache = Arc::new(std::sync::RwLock::new(Arc::new(state.snapshot())));
        let actor_alive = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let alive_guard = ActorAliveGuard(Arc::clone(&actor_alive));
        let thread = std::thread::Builder::new()
            .name("vocal-runtime-control".into())
            .spawn(move || {
                let _guard = alive_guard;
                runtime_actor(commands, &mut state);
            })
            .map_err(|error| RuntimeError::ControlClosed(error.to_string()))?;
        Ok(Self {
            control,
            snapshot_cache,
            actor_alive,
            _actor: Arc::new(ActorThread(Some(thread))),
        })
    }

    fn request<T, F>(&self, command: F) -> RuntimeResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut RuntimeInner) -> RuntimeResult<T> + Send + 'static,
    {
        let (reply, result) = std::sync::mpsc::sync_channel(1);
        let snapshot_cache = Arc::clone(&self.snapshot_cache);
        self.control
            .send(Box::new(move |state| {
                let outcome = command(state);
                if let Ok(mut cached) = snapshot_cache.write() {
                    *cached = Arc::new(state.snapshot());
                }
                // The command has dropped temporary/candidate resources. A
                // load/unload reply promises this reclamation is complete,
                // rather than racing the GUI's completed-state notification.
                if std::mem::take(&mut state.collect_memory) {
                    crate::memory::collect_idle();
                }
                let _ = reply.send(outcome);
            }))
            .map_err(|_| RuntimeError::ControlClosed("runtime control actor stopped".into()))?;
        result.recv().map_err(|_| {
            // Unwinding drops the reply sender before the actor's outer
            // exit guard. A disconnected reply already means retirement.
            self.actor_alive
                .store(false, std::sync::atomic::Ordering::Release);
            RuntimeError::ControlClosed("runtime control response dropped".into())
        })?
    }

    pub fn set_config_store(&self, store: crate::ConfigStore) -> RuntimeResult<()> {
        self.request(move |state| state.set_config_store(store))
    }

    /// Resolve a fresh/automatic backend, or recover a saved unavailable one,
    /// before model restoration. Runtime configuration remains authoritative.
    pub fn initialize_processing_backend(&self) -> RuntimeResult<Option<String>> {
        self.initialize_processing_backend_with_catalog(crate::detect_processing_backends())
    }

    /// Reuse a controller's startup probe without probing device drivers twice.
    pub fn initialize_processing_backend_with_catalog(
        &self,
        catalog: crate::ProcessingBackendCatalog,
    ) -> RuntimeResult<Option<String>> {
        self.request(move |state| state.initialize_processing_backend(catalog))
    }

    pub fn config(&self) -> RuntimeResult<RuntimeConfig> {
        Ok(self.snapshot()?.config)
    }

    pub fn snapshot(&self) -> RuntimeResult<RuntimeSnapshot> {
        if !self.actor_alive.load(std::sync::atomic::Ordering::Acquire) {
            return Err(RuntimeError::ControlClosed(
                "runtime control actor stopped".into(),
            ));
        }
        let guard = self
            .snapshot_cache
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Ok((**guard).clone())
    }

    pub fn persisted_model_path(&self) -> RuntimeResult<Option<String>> {
        Ok(self.snapshot()?.config.model_path)
    }

    pub fn scan_model_directory(&self, root: impl Into<String>) -> RuntimeResult<ModelCatalog> {
        // Directory inspection is read-only and can touch slow or
        // antivirus-scanned files. Keep it off the control actor so a catalog
        // refresh cannot delay lifecycle commands or worker ownership handoff.
        scan_model_directory_impl(root.into())
    }

    pub fn update_config(
        &self,
        config: RuntimeConfig,
        expected_revision: u64,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.request(move |state| state.update_config(config, expected_revision))
    }

    /// Update conversion parameters (`pitch_semitones`, `auto_pitch`,
    /// `index_ratio`, `protect`, `rms_mix_rate`, `response_threshold_db`)
    /// while a session is running or idle without rebuilding or reclaiming the
    /// active worker engine.
    pub fn update_live_conversion(
        &self,
        conversion: vocal_types::ConversionConfig,
        expected_revision: u64,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.request(move |state| state.update_live_conversion(conversion, expected_revision))
    }

    /// Unlock only the idle engine's automatic pitch-matching state without
    /// discarding acoustic history or SOLA state. When an audio worker owns the
    /// engine, callers should also signal `SessionControls::request_pitch_recalibration`.
    pub fn recalibrate_pitch(&self) -> RuntimeResult<()> {
        self.request(|state| {
            if let Some(engine) = state.engine.as_mut() {
                engine.recalibrate_pitch()?;
                Ok(())
            } else if state.worker_status.is_some() {
                Ok(())
            } else {
                Err(RuntimeError::State {
                    state: format!("{:?}", state.lifecycle),
                    action: "recalibrate_pitch".into(),
                })
            }
        })
    }

    /// Update display metadata while preserving the resident engine and tensor ownership.
    pub fn edit_model_metadata(
        &self,
        path: String,
        revision: String,
        edit: vocal_model::ModelMetadataEdit,
    ) -> RuntimeResult<vocal_model::ModelMetadataView> {
        self.request(move |state| {
            if state.worker_status.is_some()
                || state.worker_active
                || matches!(
                    state.lifecycle,
                    LifecycleState::Running | LifecycleState::Loading | LifecycleState::Stopping
                )
            {
                return Err(RuntimeError::State {
                    state: "audio_session_active".into(),
                    action: "edit_model_metadata".into(),
                });
            }
            let view = vocal_model::edit_model_metadata(path, &revision, edit)?;
            if state.loaded_model_path.as_deref() == Some(view.inspection.path.as_str()) {
                state.model = Some(ModelSummary::from(&view.inspection.manifest));
                state.descriptor = Some(view.inspection.manifest.descriptor());
            }
            Ok(view)
        })
    }

    /// Commit a successfully built/published TensorRT manifest, including a
    /// rebuild at the same path. The idle engine prepares replacement internal
    /// contexts before persistence; changing models still requires Model Load.
    pub fn apply_prepared_tensorrt_pipeline(
        &self,
        config: RuntimeConfig,
        expected_revision: u64,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.request(move |state| state.update_config_inner(config, expected_revision, true))
    }

    /// Commit a prepared TensorRT pipeline atomically: reloads the idle engine
    /// in place when `path` is already the loaded model, or loads `path` with
    /// `config` in the same actor turn otherwise.
    pub fn apply_or_load_prepared_tensorrt_pipeline(
        &self,
        path: impl Into<String>,
        config: RuntimeConfig,
        expected_revision: u64,
    ) -> RuntimeResult<RuntimeSnapshot> {
        let path = path.into();
        self.request(move |state| {
            if state.model.is_some() && state.loaded_model_path.as_deref() == Some(path.as_str()) {
                state.update_config_inner(config, expected_revision, true)
            } else {
                state.check_revision(expected_revision)?;
                if state.worker_status.is_some() {
                    return Err(RuntimeError::State {
                        state: "model_worker_owns_engine".into(),
                        action: "load_model".into(),
                    });
                }
                config.validate()?;
                crate::detect_processing_backends().ensure_available(config.backend)?;
                state.load_model_config(path, config)
            }
        })
    }

    pub fn load_model(&self, path: impl Into<String>) -> RuntimeResult<RuntimeSnapshot> {
        let path = path.into();
        self.request(move |state| state.load_model(path, None))
    }

    pub fn load_model_with_backend(
        &self,
        path: impl Into<String>,
        selection: crate::ModelBackendSelection,
    ) -> RuntimeResult<RuntimeSnapshot> {
        let path = path.into();
        self.request(move |state| state.load_model(path, Some(selection)))
    }

    /// Commit a prepared model and its derived configuration in one actor command.
    /// Engine construction and persistence succeed before any prior state is replaced.
    pub fn load_model_with_config(
        &self,
        path: impl Into<String>,
        config: RuntimeConfig,
        expected_revision: u64,
    ) -> RuntimeResult<RuntimeSnapshot> {
        let path = path.into();
        self.request(move |state| {
            state.check_revision(expected_revision)?;
            if state.worker_status.is_some() {
                return Err(RuntimeError::State {
                    state: "model_worker_owns_engine".into(),
                    action: "load_model".into(),
                });
            }
            config.validate()?;
            crate::detect_processing_backends().ensure_available(config.backend)?;
            state.load_model_config(path, config)
        })
    }

    pub fn unload_model(&self) -> RuntimeResult<RuntimeSnapshot> {
        self.request(RuntimeInner::unload_model)
    }

    /// Process a synchronous, non-audio block through the control actor. The
    /// live audio path uses take_engine_for_worker instead, so it never sends
    /// samples through this command channel.
    pub fn process(&self, input: &AudioChunk) -> RuntimeResult<AudioChunk> {
        let input = input.clone();
        self.request(move |state| state.process(&input))
    }

    pub fn load_model_descriptor(
        &self,
        descriptor: ModelDescriptor,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.request(move |state| state.load_model_descriptor(descriptor))
    }

    pub fn start_processing(&self) -> RuntimeResult<RuntimeSnapshot> {
        self.request(RuntimeInner::start_processing)
    }

    pub fn stop_processing(&self) -> RuntimeResult<RuntimeSnapshot> {
        self.request(RuntimeInner::stop_processing)
    }

    pub fn abort_processing_start(&self) -> RuntimeResult<RuntimeSnapshot> {
        self.request(RuntimeInner::abort_processing_start)
    }

    pub fn report_failure(
        &self,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> RuntimeResult<RuntimeSnapshot> {
        let code = code.into();
        let message = message.into();
        self.request(move |state| state.report_failure(code, message))
    }

    pub fn clear_error(&self) -> RuntimeResult<RuntimeSnapshot> {
        self.request(RuntimeInner::clear_error)
    }

    /// Transfer engine ownership to the dedicated audio/model worker after
    /// the lifecycle has entered Running.
    pub fn take_engine_for_worker(&self) -> RuntimeResult<(u64, Box<dyn InferenceEngine>)> {
        self.request(RuntimeInner::take_engine_for_worker)
    }

    /// Query idle engine timing before opening the device graph. No engine
    /// reference leaves the actor; active workers own their timing and engine.
    pub fn processing_batch_frames(&self) -> RuntimeResult<usize> {
        self.request(|state| {
            let engine = state.engine.as_ref().ok_or_else(|| RuntimeError::State {
                state: "engine_unavailable".into(),
                action: "processing_batch_frames".into(),
            })?;
            Ok(engine.preferred_batch_frames(state.config.input_format))
        })
    }

    /// Mark a reserved worker lease as started. A separate activation step
    /// lets a failed thread spawn roll back without racing a stale worker.
    pub fn activate_worker(&self, generation: u64) -> RuntimeResult<()> {
        self.request(move |state| state.activate_worker(generation))
    }

    /// Return the engine after the model worker exits. This is a control
    /// message, so the worker never touches shared runtime state directly.
    pub fn complete_worker(
        &self,
        generation: u64,
        engine: Box<dyn InferenceEngine>,
        failure: Option<(String, String)>,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.request(move |state| state.complete_worker(generation, engine, failure))
    }
}

fn runtime_actor(commands: std::sync::mpsc::Receiver<RuntimeCommand>, state: &mut RuntimeInner) {
    while let Ok(command) = commands.recv() {
        // A panic can leave a partially mutated engine. Close this actor and
        // let outstanding requests report ControlClosed before any reuse.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| command(state))).is_err() {
            break;
        }
    }
}

impl RuntimeInner {
    fn initialize_processing_backend(
        &mut self,
        catalog: crate::ProcessingBackendCatalog,
    ) -> RuntimeResult<Option<String>> {
        if self.descriptor.is_some() || self.worker_status.is_some() {
            return Err(RuntimeError::State {
                state: "model_already_loaded".into(),
                action: "initialize_processing_backend".into(),
            });
        }
        let unavailable = catalog.ensure_available(self.config.backend).err();
        if self.config.backend_auto || unavailable.is_some() {
            let mut config = self.config.clone();
            config.backend = catalog.recommended;
            if let Some(store) = &self.config_store {
                store.save(&config)?;
            }
            self.config = config;
            self.config_revision = self.config_revision.saturating_add(1);
        }
        Ok(unavailable.map(|error| {
            format!(
                "The saved processing backend is unavailable ({error}). Using {:?}.",
                self.config.backend
            )
        }))
    }

    fn set_config_store(&mut self, store: crate::ConfigStore) -> RuntimeResult<()> {
        if self.descriptor.is_some() || self.worker_status.is_some() {
            return Err(RuntimeError::State {
                state: "model_already_loaded".into(),
                action: "set_config_store".into(),
            });
        }
        let loaded = store.load()?;
        self.config_store = Some(store);
        if let Some(config) = loaded {
            self.config = config;
            self.config_revision = self.config_revision.saturating_add(1);
        }
        Ok(())
    }

    fn update_config(
        &mut self,
        config: RuntimeConfig,
        expected_revision: u64,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.update_config_inner(config, expected_revision, false)
    }

    fn update_live_conversion(
        &mut self,
        conversion: vocal_types::ConversionConfig,
        expected_revision: u64,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.check_revision(expected_revision)?;
        if matches!(
            self.lifecycle,
            LifecycleState::Loading | LifecycleState::Stopping
        ) {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "update_live_conversion".into(),
            });
        }
        conversion
            .validate()
            .map_err(|error| RuntimeError::Config(error.to_string()))?;
        if let Some(engine) = self.engine.as_ref() {
            engine.validate_config(conversion)?;
        } else if self.worker_status.is_some()
            && conversion.index_ratio > 0.0
            && !self.engine_supports_retrieval
        {
            return Err(RuntimeError::Config(
                "loaded model has no retrieval index; index_ratio must be 0".into(),
            ));
        }
        let mut next = self.config.clone();
        next.conversion = conversion;
        if let Some(store) = &self.config_store {
            store.save(&next)?;
        }
        if let Some(engine_config) = self.engine_config.as_mut() {
            engine_config.conversion = conversion;
        }
        self.config = next;
        self.config_revision = self.config_revision.saturating_add(1);
        self.last_config_update = ConfigUpdateKind::HotReload;
        Ok(self.snapshot())
    }

    fn update_config_inner(
        &mut self,
        config: RuntimeConfig,
        expected_revision: u64,
        pipeline_prepared: bool,
    ) -> RuntimeResult<RuntimeSnapshot> {
        config.validate()?;
        self.check_revision(expected_revision)?;
        if pipeline_prepared
            && (config.backend != RuntimeBackend::TensorRtRtx
                || config.tensorrt_artifacts().is_none())
        {
            return Err(RuntimeError::Config(
                "prepared pipeline requires TensorRT and a published artifacts manifest".into(),
            ));
        }
        if self.worker_status.is_some()
            || matches!(
                self.lifecycle,
                LifecycleState::Running | LifecycleState::Stopping
            )
        {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "update_config".into(),
            });
        }
        let model_needs_reload = self.descriptor.is_some()
            && config.model_path.as_deref() != self.loaded_model_path.as_deref();
        if config.backend != self.config.backend {
            crate::detect_processing_backends().ensure_available(config.backend)?;
        }
        let pending_plans =
            config.backend == RuntimeBackend::TensorRtRtx && config.tensorrt_artifacts().is_none();
        let mut change = if model_needs_reload {
            ConfigUpdateKind::LoadModelRequired
        } else {
            classify_config_change(
                self.engine_config.as_ref().unwrap_or(&self.config),
                &config,
                self.descriptor.is_some(),
            )
        };
        if pipeline_prepared && !model_needs_reload && self.descriptor.is_some() {
            change = if self.engine.is_some()
                && self
                    .engine_config
                    .as_ref()
                    .is_some_and(|applied| applied.backend == RuntimeBackend::TensorRtRtx)
            {
                ConfigUpdateKind::ReloadTensorRtPipeline
            } else {
                ConfigUpdateKind::RebuildEngine
            };
        }
        if !model_needs_reload && self.descriptor.is_some() && self.engine.is_none() {
            change = ConfigUpdateKind::RebuildEngine;
        }
        if pending_plans && !model_needs_reload {
            change = ConfigUpdateKind::PlanBuildRequired;
        }
        if matches!(
            change,
            ConfigUpdateKind::RebuildEngine | ConfigUpdateKind::ReloadTensorRtPipeline
        ) || (pending_plans
            && self.engine.is_some()
            && self
                .engine_config
                .as_ref()
                .is_none_or(|applied| applied.backend != config.backend))
        {
            // Mark before preparation so failed candidates are reclaimed too.
            self.collect_memory = true;
        }
        let replacement = if change == ConfigUpdateKind::RebuildEngine {
            self.descriptor
                .as_ref()
                .map(|descriptor| {
                    create_runtime_engine(
                        &config,
                        descriptor,
                        self.loaded_model_path.as_deref().map(Path::new),
                        self.model_is_canonical_rvc,
                    )
                })
                .transpose()?
        } else {
            None
        };
        if !matches!(
            change,
            ConfigUpdateKind::LoadModelRequired | ConfigUpdateKind::PlanBuildRequired
        ) && let Some(engine) = replacement.as_ref().or(self.engine.as_ref())
        {
            engine.validate_config(config.conversion)?;
        }
        // A prepared reload holds the old engine unchanged until persistence
        // succeeds. Dropping it on save failure also drops all candidate GPU state.
        {
            let prepared = if change == ConfigUpdateKind::ReloadTensorRtPipeline {
                let reload = engine_reload_config(&config)?;
                self.engine
                    .as_mut()
                    .map(|engine| engine.prepare_reload_config(reload))
                    .transpose()?
            } else {
                None
            };
            if let Some(store) = &self.config_store {
                store.save(&config)?;
            }
            if let Some(prepared) = prepared {
                prepared.commit();
            }
        }
        if !matches!(
            change,
            ConfigUpdateKind::LoadModelRequired | ConfigUpdateKind::PlanBuildRequired
        ) && (replacement.is_some() || self.engine.is_some())
        {
            self.engine_config = Some(config.clone());
        }
        self.config = config;
        self.config_revision = self.config_revision.saturating_add(1);
        self.last_config_update = change;
        if replacement.is_some() {
            self.engine_supports_retrieval = replacement
                .as_ref()
                .is_none_or(|engine| engine.supports_retrieval_ratio());
            self.engine = replacement;
            self.lifecycle = LifecycleState::Ready;
            self.last_error = None;
        } else if change == ConfigUpdateKind::ReloadTensorRtPipeline
            && let Some(engine) = self.engine.as_ref()
        {
            self.engine_supports_retrieval = engine.supports_retrieval_ratio();
            self.lifecycle = LifecycleState::Ready;
            self.last_error = None;
        } else if pending_plans
            && self
                .engine_config
                .as_ref()
                .is_none_or(|applied| applied.backend != self.config.backend)
        {
            // Keep the parsed model resident but never run the old backend
            // under the newly selected backend's name.
            self.engine = None;
            self.engine_config = None;
            self.engine_supports_retrieval = true;
            self.lifecycle = LifecycleState::Created;
        }
        Ok(self.snapshot())
    }

    fn load_model(
        &mut self,
        path: String,
        selection: Option<crate::ModelBackendSelection>,
    ) -> RuntimeResult<RuntimeSnapshot> {
        if self.worker_status.is_some() {
            return Err(RuntimeError::State {
                state: "model_worker_owns_engine".into(),
                action: "load_model".into(),
            });
        }
        let mut config = self.config.clone();
        let previous_artifacts = self.config.tensorrt_artifacts().map(str::to_owned);
        let mut preserve_artifacts = false;
        if let Some(selection) = selection {
            self.check_revision(selection.expected_revision)?;
            let catalog = crate::detect_processing_backends();
            config.backend = if selection.automatic {
                catalog.recommended
            } else {
                selection.backend
            };
            catalog.ensure_available(config.backend)?;
            config.backend_auto = selection.automatic;
            preserve_artifacts =
                selection.preserve_artifacts_path || selection.artifacts_path != previous_artifacts;
            config.tensorrt.artifacts_path = selection.artifacts_path.clone();
            config.tensorrt_artifacts_path = selection.artifacts_path;
            if config.backend == RuntimeBackend::DirectMl {
                config.directml_sources_path = selection.directml_sources_path;
                config.directml_device_id = selection.directml_device_id;
            }
            config.validate()?;
        }
        // Switching to a different voice model (on any backend, including CPU
        // or DirectML, and regardless of whether the prior voice used auto-built
        // or custom TensorRT plans) unconditionally clears the prior voice's
        // artifacts unless the caller explicitly supplied or confirmed them in
        // `selection`. Fresh runtimes with no prior model (e.g. FFI/CLI) keep
        // their prepared `artifacts_path`.
        if !preserve_artifacts
            && let Some(prev) = self
                .loaded_model_path
                .as_deref()
                .or(self.config.model_path.as_deref())
            && resolve_model_path(Path::new(&path))
                .ok()
                .is_some_and(|resolved| resolved.display().to_string() != prev)
        {
            config.tensorrt.artifacts_path = None;
            config.tensorrt_artifacts_path = None;
        }
        self.load_model_config(path, config)
    }

    fn load_model_config(
        &mut self,
        path: String,
        config: RuntimeConfig,
    ) -> RuntimeResult<RuntimeSnapshot> {
        if self.worker_status.is_some() {
            return Err(RuntimeError::State {
                state: "model_worker_owns_engine".into(),
                action: "load_model".into(),
            });
        }
        self.transition(LifecycleState::Loading, "load_model")?;
        self.collect_memory = true;
        match self.load_model_inner(path, config) {
            Ok(snapshot) => Ok(snapshot),
            Err(error) => {
                self.fail(&error);
                Err(error)
            }
        }
    }

    fn unload_model(&mut self) -> RuntimeResult<RuntimeSnapshot> {
        if self.worker_status.is_some()
            || matches!(
                self.lifecycle,
                LifecycleState::Loading | LifecycleState::Running | LifecycleState::Stopping
            )
        {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "unload_model".into(),
            });
        }
        let mut config = self.config.clone();
        config.model_path = None;
        config.tensorrt.artifacts_path = None;
        config.tensorrt_artifacts_path = None;
        if let Some(store) = &self.config_store {
            store.save(&config)?;
        }
        self.collect_memory = true;
        self.engine = None;
        self.engine_config = None;
        self.engine_supports_retrieval = true;
        self.worker_status = None;
        self.worker_active = false;
        self.worker_generation = self.worker_generation.wrapping_add(1);
        self.model = None;
        self.descriptor = None;
        self.loaded_model_path = None;
        self.model_is_canonical_rvc = false;
        self.config = config;
        self.metrics = LatencyMetrics::default();
        self.config_revision = self.config_revision.saturating_add(1);
        self.last_config_update = ConfigUpdateKind::Unchanged;
        self.lifecycle = LifecycleState::Created;
        self.last_error = None;
        Ok(self.snapshot())
    }

    fn process(&mut self, input: &AudioChunk) -> RuntimeResult<AudioChunk> {
        if input.samples.len() > MAX_CONTROL_BLOCK_SAMPLES {
            return Err(RuntimeError::Config(format!(
                "control block exceeds {MAX_CONTROL_BLOCK_SAMPLES} samples"
            )));
        }
        input.validate()?;
        if self.lifecycle != LifecycleState::Running {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "process".into(),
            });
        }
        let config = self.config.conversion;
        let engine = self.engine.as_mut().ok_or_else(|| RuntimeError::State {
            state: "model_worker_owns_engine".into(),
            action: "process".into(),
        })?;
        match engine.process(input, config) {
            Ok(output) => {
                self.metrics = engine.metrics();
                Ok(output)
            }
            Err(error) => {
                self.last_error = Some(RuntimeErrorInfo {
                    code: error.code().into(),
                    message: error.to_string(),
                });
                self.lifecycle = LifecycleState::Failed;
                Err(error.into())
            }
        }
    }

    fn load_model_descriptor(
        &mut self,
        descriptor: ModelDescriptor,
    ) -> RuntimeResult<RuntimeSnapshot> {
        if self.worker_status.is_some() {
            return Err(RuntimeError::State {
                state: "model_worker_owns_engine".into(),
                action: "load_model_descriptor".into(),
            });
        }
        self.transition(LifecycleState::Loading, "load_model_descriptor")?;
        self.collect_memory = true;
        let result = (|| {
            descriptor.validate()?;
            let config = self.config.clone();
            let engine = create_runtime_engine(&config, &descriptor, None, false)?;
            if let Some(store) = &self.config_store {
                let mut persisted = config.clone();
                persisted.model_path = None;
                store.save(&persisted)?;
            }
            self.config.model_path = None;
            self.config_revision = self.config_revision.saturating_add(1);
            self.model = Some(ModelSummary::from_descriptor(&descriptor));
            self.descriptor = Some(descriptor);
            self.loaded_model_path = None;
            self.model_is_canonical_rvc = false;
            self.engine_supports_retrieval = engine.supports_retrieval_ratio();
            self.engine = Some(engine);
            self.engine_config = Some(self.config.clone());
            self.worker_status = None;
            self.worker_active = false;
            self.lifecycle = LifecycleState::Ready;
            self.last_config_update = ConfigUpdateKind::Unchanged;
            self.last_error = None;
            Ok(self.snapshot())
        })();
        match result {
            Ok(snapshot) => Ok(snapshot),
            Err(error) => {
                self.fail(&error);
                Err(error)
            }
        }
    }

    fn start_processing(&mut self) -> RuntimeResult<RuntimeSnapshot> {
        if self.worker_status.is_some()
            || matches!(
                self.lifecycle,
                LifecycleState::Loading | LifecycleState::Running | LifecycleState::Stopping
            )
        {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "start_while_active".into(),
            });
        }
        if self.config.backend == RuntimeBackend::TensorRtRtx {
            crate::detect_processing_backends().ensure_available(self.config.backend)?;
        }
        if matches!(
            self.last_config_update,
            ConfigUpdateKind::PlanBuildRequired | ConfigUpdateKind::LoadModelRequired
        ) {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.last_config_update),
                action: "start_before_engine_preparation".into(),
            });
        }
        if self.descriptor.is_none() || self.engine.is_none() {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "start_without_model".into(),
            });
        }
        if !self.lifecycle.can_transition_to(LifecycleState::Running) {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "start".into(),
            });
        }
        let engine = self.engine.as_mut().expect("engine checked above");
        engine.validate_config(self.config.conversion)?;
        engine.reset_stream()?;
        self.lifecycle = LifecycleState::Running;
        self.last_error = None;
        Ok(self.snapshot())
    }

    fn stop_processing(&mut self) -> RuntimeResult<RuntimeSnapshot> {
        if !matches!(
            self.lifecycle,
            LifecycleState::Running | LifecycleState::Ready
        ) {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "stop".into(),
            });
        }
        self.lifecycle = if self.worker_status.is_some() {
            LifecycleState::Stopping
        } else {
            LifecycleState::Stopped
        };
        Ok(self.snapshot())
    }

    fn abort_processing_start(&mut self) -> RuntimeResult<RuntimeSnapshot> {
        if self.lifecycle != LifecycleState::Running {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "abort_processing_start".into(),
            });
        }
        if self.worker_status.is_some() {
            if self.worker_active {
                return Err(RuntimeError::State {
                    state: format!("{:?}", self.lifecycle),
                    action: "abort_processing_start_with_active_worker".into(),
                });
            }
            self.worker_status = None;
            self.worker_generation = self.worker_generation.wrapping_add(1);
        }
        if self.engine.is_none()
            && let Some(descriptor) = self.descriptor.as_ref()
        {
            self.collect_memory = true;
            let engine = match create_runtime_engine(
                &self.config,
                descriptor,
                self.loaded_model_path.as_deref().map(Path::new),
                self.model_is_canonical_rvc,
            ) {
                Ok(engine) => engine,
                Err(error) => {
                    self.engine_config = None;
                    self.fail(&error);
                    return Err(error);
                }
            };
            self.engine_supports_retrieval = engine.supports_retrieval_ratio();
            self.engine = Some(engine);
            self.engine_config = Some(self.config.clone());
        }
        self.lifecycle = if self.engine.is_some() {
            LifecycleState::Ready
        } else {
            LifecycleState::Created
        };
        Ok(self.snapshot())
    }

    fn report_failure(
        &mut self,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> RuntimeResult<RuntimeSnapshot> {
        self.lifecycle = LifecycleState::Failed;
        self.last_error = Some(RuntimeErrorInfo {
            code: code.into(),
            message: message.into(),
        });
        Ok(self.snapshot())
    }

    fn clear_error(&mut self) -> RuntimeResult<RuntimeSnapshot> {
        if self.worker_status.is_some()
            || matches!(
                self.lifecycle,
                LifecycleState::Loading | LifecycleState::Running | LifecycleState::Stopping
            )
        {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "clear_error_while_worker_active".into(),
            });
        }
        if let Some(engine) = self.engine.as_mut() {
            engine.reset_stream()?;
        }
        self.last_error = None;
        if self.lifecycle == LifecycleState::Failed {
            self.lifecycle = if self.engine.is_some() {
                LifecycleState::Ready
            } else {
                LifecycleState::Created
            };
        }
        Ok(self.snapshot())
    }

    fn load_model_inner(
        &mut self,
        path: String,
        mut config: RuntimeConfig,
    ) -> RuntimeResult<RuntimeSnapshot> {
        let input = resolve_model_path(Path::new(&path))?;
        if !input.is_file() {
            return Err(RuntimeError::Config(format!(
                "model path does not exist: {path}"
            )));
        }
        let (manifest, is_canonical_rvc, has_retrieval) = if input
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| {
                value.eq_ignore_ascii_case("vfr") || value.eq_ignore_ascii_case("vfrm")
            }) {
            let inspection = vocal_model::inspect_model_artifact(&input)?;
            if !inspection.components.synth.present {
                return Err(RuntimeError::Config(
                    "select a voice model; this file contains only acoustic weights".into(),
                ));
            }
            // Validate only the VFRM directory header rather than loading
            // hundreds of MiB of Synth weights and raw FAISS bytes into RAM.
            let is_canonical_rvc = vocal_model::read_rvc_synth_header(&input).is_ok();
            let has_retrieval = inspection.components.retrieval.present;
            (inspection.manifest, is_canonical_rvc, has_retrieval)
        } else {
            let mut loader = ModelLoader::new(Default::default())?;
            let manifest = loader.load_manifest(&input)?;
            let root = input.parent().unwrap_or_else(|| Path::new("."));
            let package = loader.load_rvc_directory(root, manifest.clone())?;
            let is_canonical_rvc = package.metadata["canonical_schema"].as_str()
                == Some(vocal_model::RVC_TENSOR_SCHEMA);
            let has_retrieval = package.tensor("aux.retrieval.faiss").is_some();
            (manifest, is_canonical_rvc, has_retrieval)
        };
        let descriptor = manifest.descriptor();
        config.model_path = Some(input.display().to_string());
        let pending_plans =
            config.backend == RuntimeBackend::TensorRtRtx && config.tensorrt_artifacts().is_none();
        self.collect_memory = true;
        let engine = if pending_plans {
            crate::detect_processing_backends().ensure_available(config.backend)?;
            None
        } else {
            Some(engine::build_runtime_engine(
                &config,
                &descriptor,
                Some(input.as_path()),
                is_canonical_rvc,
            )?)
        };
        reconcile_model_retrieval(&mut config, engine.as_deref(), has_retrieval)?;
        if let Some(store) = &self.config_store {
            store.save(&config)?;
        }
        self.config = config;
        self.config_revision = self.config_revision.saturating_add(1);
        self.model = Some(ModelSummary::from(&manifest));
        self.descriptor = Some(descriptor);
        self.loaded_model_path = Some(input.display().to_string());
        self.model_is_canonical_rvc = is_canonical_rvc;
        self.engine_supports_retrieval = engine
            .as_ref()
            .is_none_or(|engine| engine.supports_retrieval_ratio());
        self.engine = engine;
        self.engine_config = self.engine.as_ref().map(|_| self.config.clone());
        self.worker_status = None;
        self.worker_active = false;
        self.lifecycle = if pending_plans {
            LifecycleState::Created
        } else {
            LifecycleState::Ready
        };
        self.last_config_update = if pending_plans {
            ConfigUpdateKind::PlanBuildRequired
        } else {
            ConfigUpdateKind::Unchanged
        };
        self.last_error = None;
        Ok(self.snapshot())
    }

    fn take_engine_for_worker(&mut self) -> RuntimeResult<(u64, Box<dyn InferenceEngine>)> {
        if self.lifecycle != LifecycleState::Running {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "take_engine_for_worker".into(),
            });
        }
        let engine = self.engine.take().ok_or_else(|| RuntimeError::State {
            state: "model_worker_owns_engine".into(),
            action: "take_engine_for_worker".into(),
        })?;
        self.worker_generation = self.worker_generation.wrapping_add(1);
        self.worker_active = false;
        self.worker_status = Some(engine.status());
        Ok((self.worker_generation, engine))
    }

    fn activate_worker(&mut self, generation: u64) -> RuntimeResult<()> {
        if self.lifecycle != LifecycleState::Running
            || self.worker_active
            || self.worker_generation != generation
            || self.worker_status.is_none()
        {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "activate_stale_worker".into(),
            });
        }
        self.worker_active = true;
        Ok(())
    }

    fn complete_worker(
        &mut self,
        generation: u64,
        mut engine: Box<dyn InferenceEngine>,
        failure: Option<(String, String)>,
    ) -> RuntimeResult<RuntimeSnapshot> {
        if self.engine.is_some()
            || self.worker_status.is_none()
            || self.worker_generation != generation
        {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: "complete_worker_without_active_worker".into(),
            });
        }
        engine.flush_idle_caches();
        self.metrics = engine.metrics();
        self.worker_status = None;
        self.worker_active = false;
        self.engine_supports_retrieval = engine.supports_retrieval_ratio();
        self.engine = Some(engine);
        if let Some((code, message)) = failure {
            self.lifecycle = LifecycleState::Failed;
            self.last_error = Some(RuntimeErrorInfo { code, message });
        } else if self.lifecycle == LifecycleState::Stopping {
            self.lifecycle = LifecycleState::Stopped;
        }
        Ok(self.snapshot())
    }

    fn transition(&mut self, next: LifecycleState, action: &str) -> RuntimeResult<()> {
        if !self.lifecycle.can_transition_to(next) {
            return Err(RuntimeError::State {
                state: format!("{:?}", self.lifecycle),
                action: action.into(),
            });
        }
        self.lifecycle = next;
        Ok(())
    }

    fn fail(&mut self, error: &RuntimeError) {
        self.lifecycle = LifecycleState::Failed;
        self.last_error = Some(RuntimeErrorInfo {
            code: error.code().into(),
            message: error.to_string(),
        });
    }

    fn check_revision(&self, expected: u64) -> RuntimeResult<()> {
        if self.config_revision != expected {
            return Err(RuntimeError::ConfigConflict {
                expected,
                actual: self.config_revision,
            });
        }
        Ok(())
    }
}

impl RuntimeInner {
    fn snapshot(&self) -> RuntimeSnapshot {
        RuntimeSnapshot {
            lifecycle: self.lifecycle,
            config: self.config.clone(),
            config_revision: self.config_revision,
            last_config_update: self.last_config_update,
            model: self.model.clone(),
            metrics: self.metrics.into(),
            engine: self
                .engine
                .as_ref()
                .map(|engine| engine.status())
                .or_else(|| self.worker_status.clone())
                .map(|status| {
                    let mut status: RuntimeEngineStatus = status.into();
                    status.state = self.lifecycle;
                    status.supports_retrieval = self.engine_supports_retrieval;
                    status
                }),
            last_error: self.last_error.clone(),
        }
    }
}

#[cfg(test)]
mod tests;
