use crate::{
    RuntimeBackend, RuntimeConfig,
    error::{RuntimeError, RuntimeResult},
};
use std::path::PathBuf;
use vocal_engine::{
    EngineConfig, EngineReloadConfig, InferenceEngine, TensorRtReloadConfig, create_engine,
};
use vocal_model::ModelPackage;
use vocal_types::ModelDescriptor;

pub(super) fn create_runtime_engine(
    config: &RuntimeConfig,
    descriptor: &ModelDescriptor,
    package: Option<&ModelPackage>,
) -> RuntimeResult<Box<dyn InferenceEngine>> {
    let engine = build_runtime_engine(config, descriptor, package)?;
    engine.validate_config(config.conversion)?;
    Ok(engine)
}

pub(super) fn engine_reload_config(config: &RuntimeConfig) -> RuntimeResult<EngineReloadConfig> {
    let artifacts_path = config
        .tensorrt_artifacts()
        .ok_or_else(|| RuntimeError::Config("TensorRT artifacts path is not configured".into()))?;
    Ok(EngineReloadConfig {
        backend: config.backend.engine_kind(),
        tensorrt: Some(TensorRtReloadConfig {
            artifacts_path: PathBuf::from(artifacts_path),
            speaker_id: config.speaker_id,
            window_samples: config.tensorrt_window(),
            graph_mode: config.tensorrt.graph_mode.clone(),
            cuda_graph: config.tensorrt.cuda_graph,
            native_cuda_graph: config.tensorrt.native_cuda_graph,
            graph_cache_size: config.tensorrt.graph_cache_size,
            parallel_acoustic: config.tensorrt.parallel_acoustic,
            async_audio_d2h: config.tensorrt.async_audio_d2h,
        }),
    })
}

fn build_runtime_engine(
    config: &RuntimeConfig,
    descriptor: &ModelDescriptor,
    #[allow(unused_variables)] package: Option<&ModelPackage>,
) -> RuntimeResult<Box<dyn InferenceEngine>> {
    #[cfg(not(feature = "cpu-graph"))]
    if config.backend == RuntimeBackend::RvcCpu
        && package.is_some_and(|p| {
            p.metadata["canonical_schema"].as_str() == Some(vocal_model::RVC_TENSOR_SCHEMA)
        })
    {
        return Err(RuntimeError::Config(
            "CPU model inference requires the cpu-graph feature".into(),
        ));
    }
    #[cfg(feature = "cpu-graph")]
    if config.backend == RuntimeBackend::RvcCpu
        && package.is_some_and(|p| {
            p.metadata["canonical_schema"].as_str() == Some(vocal_model::RVC_TENSOR_SCHEMA)
        })
    {
        return crate::cpu::create(config, descriptor);
    }
    if config.backend == RuntimeBackend::TensorRtRtx {
        crate::detect_processing_backends().ensure_available(config.backend)?;
        #[cfg(feature = "tensorrt-rtx")]
        {
            let package = package.ok_or_else(|| {
                RuntimeError::Config("TensorRT backend requires a loaded VFRM model package".into())
            })?;
            let artifacts_path = config.tensorrt_artifacts().ok_or_else(|| {
                RuntimeError::Config("TensorRT artifacts path is not configured".into())
            })?;
            let mut trt_config = vocal_tensorrt::TensorRtConfig::from_env()
                .map_err(|error| RuntimeError::Config(error.to_string()))?;
            let gui = &config.tensorrt;
            trt_config.runtime.cuda_graph = gui.cuda_graph;
            trt_config.runtime.native_cuda_graph = gui.native_cuda_graph;
            trt_config.runtime.graph_cache_size = gui.graph_cache_size;
            trt_config.runtime.parallel_acoustic = gui.parallel_acoustic;
            trt_config.runtime.async_audio_d2h = gui.async_audio_d2h;
            if let Some(mode) = vocal_tensorrt::GraphReplayMode::parse(&gui.graph_mode) {
                trt_config.runtime.graph_mode = mode;
            } else {
                return Err(RuntimeError::Config(format!(
                    "invalid TensorRT graph mode: {}",
                    gui.graph_mode
                )));
            }
            let trt = vocal_engine::TensorRtBackendConfig::for_package(
                PathBuf::from(artifacts_path),
                config.speaker_id,
                config.tensorrt_window(),
                trt_config.runtime,
                trt_config.diagnostics,
            );
            return Ok(Box::new(vocal_engine::TensorRtEngine::from_package(
                descriptor.clone(),
                package,
                trt,
            )?));
        }
        #[cfg(not(feature = "tensorrt-rtx"))]
        {
            return Err(vocal_engine::EngineError::BackendUnavailable(
                "TensorRT backend requires the vocal-runtime/tensorrt-rtx feature".into(),
            )
            .into());
        }
    }
    if config.backend == RuntimeBackend::DirectMl {
        crate::detect_processing_backends().ensure_available(config.backend)?;
        #[cfg(feature = "directml")]
        return crate::directml::create(config, descriptor);
        #[cfg(not(feature = "directml"))]
        return Err(RuntimeError::Config(
            "DirectML requires the directml feature".into(),
        ));
    }
    Ok(create_engine(EngineConfig {
        backend: config.backend.engine_kind(),
        model: descriptor.clone(),
        tensorrt: None,
        directml: None,
        cpu: None,
    })?)
}
