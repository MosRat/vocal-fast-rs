//! Shared application runtime used by CLI and Tauri controllers.
//!
//! The public context is a bounded control-channel handle. A single actor
//! owns lifecycle/configuration state and the idle engine. During an active
//! audio session the engine is transferred to the model worker, while capture
//! and render remain on their own SPSC rings. Controllers provide presentation
//! and transport: Tauri owns device views, while CLI owns argument parsing and
//! output.

#[cfg(feature = "audio-host")]
pub mod audio_host;
mod capabilities;
mod config;
#[cfg(feature = "cpu-graph")]
mod cpu;
#[cfg(feature = "directml")]
mod directml;
mod error;
mod memory;
#[cfg(feature = "model-import")]
pub mod model_library;
mod offline_bundle;
pub mod paths;
pub mod pipeline_prep;
mod state;

pub use capabilities::{
    BackendAvailability, CpuCapabilities, ProcessingBackendCatalog, ProcessingDevice,
    ProcessingDeviceKind, detect_processing_backends, detect_tensor_rt_backend,
    refresh_processing_backends,
};
pub use config::{
    ConfigStore, ConfigUpdateKind, DeviceConfig, ModelBackendSelection,
    RUNTIME_CONFIG_SCHEMA_VERSION, RuntimeBackend, RuntimeConfig, TensorRtPipelineConfig,
    classify_config_change,
};
pub use error::{RuntimeError, RuntimeResult};
pub use offline_bundle::{
    prepare_offline_bundle, resolve_local_shared_acoustics,
    resolve_local_shared_acoustics_for_version,
};
pub use paths::{DataPaths, VOCAL_DATA_DIR_ENV};
pub use pipeline_prep::{
    PipelinePrepEvent, PipelinePrepStage, PrepareTensorRtOptions, PreparedTensorRt,
    prepare_tensorrt_pipeline, prepare_tensorrt_pipeline_cancellable,
};
pub use state::{
    ModelCatalog, ModelCatalogEntry, ModelCatalogIssue, ModelSummary, RuntimeContext,
    RuntimeEngineStatus, RuntimeErrorInfo, RuntimeMetrics, RuntimeSnapshot,
};
pub use vocal_model::ModelArtifactKind;
#[cfg(feature = "tensorrt-rtx")]
pub use vocal_tensorrt::RUNTIME_DLL as TENSORRT_RUNTIME_DLL;
