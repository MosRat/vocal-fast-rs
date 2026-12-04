use crate::cli_config::{env_value, retrieval_ratio_from_env};
use crate::{cli_error::CliResult, offline_command, read_f32_audio};
#[cfg(any(feature = "tensorrt-rtx", feature = "directml"))]
use std::fs;
use std::path::PathBuf;
use vocal_audio::{resample_linear, write_wav_pcm16};
use vocal_engine::{
    BackendKind, EngineConfig, InferenceEngine,
    offline::{EngineOfflinePipeline, OfflineRunConfig, run_offline},
};
#[cfg(feature = "directml")]
use vocal_model::load_cache;
use vocal_types::{AudioFormat, ModelDescriptor};

/// Run any backend through the shared offline window runner.  The optional
/// TensorRT artifact path is only interpreted for the `tensorrt` backend;
/// passthrough and CPU RVC use the same command and model package format.
pub(super) fn run_offline_pipeline(
    backend_name: &str,
    cache: PathBuf,
    input: PathBuf,
    output: Option<PathBuf>,
    artifacts: Option<PathBuf>,
) -> CliResult<()> {
    let backend = parse_offline_backend(backend_name)?;
    if backend == BackendKind::RvcCpuPipeline && !cfg!(feature = "cpu-graph") {
        return Err("CPU model inference requires --features cpu-graph".into());
    }
    if matches!(backend, BackendKind::DirectMl | BackendKind::TensorRtRtx)
        || (cfg!(feature = "cpu-graph") && backend == BackendKind::RvcCpuPipeline)
    {
        offline_command::run(backend, cache, input, output, artifacts)
    } else {
        run_streaming_pipeline(backend_name, cache, input, output, artifacts)
    }
}

pub(super) fn run_streaming_pipeline(
    backend_name: &str,
    cache: PathBuf,
    input: PathBuf,
    output: Option<PathBuf>,
    artifacts: Option<PathBuf>,
) -> CliResult<()> {
    let backend = parse_offline_backend(backend_name)?;
    let ratio = retrieval_ratio_from_env()?;
    let package = vocal_model::load_voice_cache_shared(&cache)?;
    let descriptor = package.manifest.descriptor();
    let (engine, window_samples) = create_offline_engine(
        backend,
        descriptor.clone(),
        cache.clone(),
        artifacts.clone(),
    )?;
    let samples = read_f32_audio(&input)?;
    if samples.is_empty() {
        return Err("offline input contains no samples".into());
    }
    let mut pipeline = EngineOfflinePipeline::new(backend, engine, AudioFormat::MONO_16K)?;
    let config = OfflineRunConfig {
        window_samples,
        conversion: vocal_types::ConversionConfig {
            index_ratio: ratio,
            ..Default::default()
        },
        ..Default::default()
    };
    // TensorRT performs SOLA/crossfade in its streaming engine because it
    // needs the extended model output before cropping each callback. The
    // shared runner concatenates the already-cropped blocks here; future
    // backends may opt into OfflineRunConfig's generic join policy directly.
    let (audio_16k, report) = run_offline(&mut pipeline, &samples, &config)?;
    let output_rate = descriptor.sample_rate;
    if let Some(output_path) = output {
        let audio = resample_linear(&audio_16k, 16_000, output_rate);
        write_wav_pcm16(&output_path, output_rate, &audio)
            .map_err(|error| format!("write output WAV {}: {error}", output_path.display()))?;
    }
    println!(
        "{}",
        serde_json::json!({
            "backend": backend_name,
            "model": cache,
            "input": input,
            "output_sample_rate": output_rate,
            "input_samples_16k": report.input_samples,
            "output_samples_16k": report.output_samples,
            "windows": report.windows,
            "window_samples": config.window_samples,
            "crossfade_samples": config.crossfade_samples,
            "sola_search_samples": config.sola_search_samples,
            "elapsed_ms": report.elapsed_ms,
            "engine_metrics": report.metrics,
            "artifacts": artifacts,
        })
    );
    Ok(())
}

fn parse_offline_backend(value: &str) -> CliResult<BackendKind> {
    match value.to_ascii_lowercase().as_str() {
        "passthrough" | "pass" => Ok(BackendKind::Passthrough),
        "cpu" | "rvc-cpu" | "rvc_cpu" => Ok(BackendKind::RvcCpuPipeline),
        "tensorrt" | "trt" | "tensorrt-rtx" | "tensorrt_rtx" => Ok(BackendKind::TensorRtRtx),
        "directml" | "dml" => Ok(BackendKind::DirectMl),
        _ => Err(format!(
            "unknown offline backend {value}; expected passthrough, cpu, tensorrt, or directml"
        )
        .into()),
    }
}

#[cfg(feature = "directml")]
pub(super) fn prepare_dml(
    synth: PathBuf,
    hubert: PathBuf,
    rmvpe: PathBuf,
    output: PathBuf,
    window: usize,
) -> CliResult<()> {
    let config = match window {
        44960 => vocal_directml::DirectMlConfig::realtime_44960(),
        11200 => vocal_directml::DirectMlConfig::realtime_11200(),
        _ => return Err("prepare-dml supports the 11200 and 44960 reference windows".into()),
    };
    load_cache(&synth)?.validate_rvc_synth()?;
    load_cache(&hubert)?.validate_acoustic(Some(vocal_model::AcousticKind::Hubert))?;
    load_cache(&rmvpe)?.validate_acoustic(Some(vocal_model::AcousticKind::Rmvpe))?;
    let sources = vocal_directml::DirectMlSources {
        synth: fs::canonicalize(synth)?,
        hubert: fs::canonicalize(hubert)?,
        rmvpe: fs::canonicalize(rmvpe)?,
        config,
        enable_retrieval: false,
    };
    sources.save(&output)?;
    println!(
        "{}",
        serde_json::json!({"sources":output,"window_samples":window,"backend":"directml"})
    );
    Ok(())
}

#[cfg(not(feature = "directml"))]
pub(super) fn prepare_dml(
    _synth: PathBuf,
    _hubert: PathBuf,
    _rmvpe: PathBuf,
    _output: PathBuf,
    _window: usize,
) -> CliResult<()> {
    Err("DirectML preparation requires --features directml".into())
}

fn create_offline_engine(
    backend: BackendKind,
    descriptor: ModelDescriptor,
    cache: PathBuf,
    artifacts: Option<PathBuf>,
) -> CliResult<(Box<dyn InferenceEngine>, usize)> {
    match backend {
        BackendKind::DirectMl => {
            #[cfg(feature = "directml")]
            {
                let (sources, path) = if let Some(path) = artifacts {
                    (vocal_directml::DirectMlSources::load(&path)?, path)
                } else {
                    vocal_directml::DirectMlSources::prepare_bundle(
                        &cache,
                        vocal_directml::DirectMlSources::default_cache_root(),
                        vocal_directml::DirectMlConfig::realtime_44960(),
                    )?
                };
                let chunk =
                    vocal_engine::DirectMlStreamConfig::for_window(sources.config.window_samples)
                        .chunk_samples_16k;
                let engine =
                    vocal_engine::create_engine(EngineConfig::with_directml(descriptor, path))?;
                Ok((engine, chunk))
            }
            #[cfg(not(feature = "directml"))]
            {
                let _ = (descriptor, cache, artifacts);
                Err("DirectML offline execution requires --features directml".into())
            }
        }
        BackendKind::RvcCpuPipeline => {
            #[cfg(feature = "cpu-graph")]
            {
                let sources = vocal_engine::offline::OfflineModelSources::from_bundle(
                    &cache,
                    vocal_engine::offline::OfflineModelSources::default_cache_root(),
                )?;
                let threads = env_value("VOCAL_CPU_THREADS", 0)?;
                let window = env_value("VOCAL_CPU_WINDOW_SAMPLES", 11200)?;
                let config = EngineConfig::with_cpu_graph(
                    descriptor,
                    vocal_engine::CpuEngineSpec {
                        synth: sources.synth,
                        hubert: sources.hubert,
                        rmvpe: sources.rmvpe,
                        execution: vocal_engine::CpuExecutionConfig {
                            threads,
                            ..Default::default()
                        },
                        window_samples: window,
                        speaker_id: 0,
                    },
                );
                let chunk = vocal_engine::CpuStreamConfig::for_window(window).chunk_samples_16k;
                Ok((vocal_engine::create_engine(config)?, chunk))
            }
            #[cfg(not(feature = "cpu-graph"))]
            {
                let _ = (descriptor, cache, artifacts);
                Err("CPU model inference requires --features cpu-graph".into())
            }
        }
        BackendKind::Passthrough => {
            let engine = vocal_engine::create_engine(EngineConfig::portable(backend, descriptor))?;
            Ok((
                engine,
                offline_window_from_env_with_default(
                    vocal_engine::offline::DEFAULT_WINDOW_SAMPLES,
                )?,
            ))
        }
        BackendKind::TensorRtRtx => {
            #[cfg(feature = "tensorrt-rtx")]
            {
                let artifacts_path = artifacts.ok_or(
                    "TensorRT offline execution requires the compiled pipeline.json artifact",
                )?;
                let mut config =
                    EngineConfig::with_tensorrt(descriptor, artifacts_path.clone(), cache);
                let profile: vocal_tensorrt::RvcTrtPipelineArtifacts =
                    serde_json::from_slice(&fs::read(&artifacts_path)?)?;
                let model_window_samples = profile.profile.max_samples.max(1) as usize;
                let window_samples = offline_window_from_env_with_default(
                    vocal_tensorrt::RvcRealtimeConfig::applio().chunk_samples_16k,
                )?;
                if window_samples > model_window_samples {
                    return Err(format!(
                        "TensorRT offline block {} exceeds model context window {}",
                        window_samples, model_window_samples
                    )
                    .into());
                }
                if let Some(spec) = config.tensorrt.as_mut() {
                    // `window_samples` in the engine spec is the TensorRT
                    // context shape. The offline runner advances the
                    // realtime worker by the smaller playback block above.
                    spec.window_samples = Some(model_window_samples);
                }
                let engine = vocal_engine::create_engine(config)?;
                Ok((engine, window_samples))
            }
            #[cfg(not(feature = "tensorrt-rtx"))]
            {
                let _ = (descriptor, cache, artifacts);
                Err("TensorRT offline execution requires --features tensorrt-rtx".into())
            }
        }
    }
}

fn offline_window_from_env_with_default(default: usize) -> CliResult<usize> {
    let samples = env_value("VOCAL_OFFLINE_WINDOW_SAMPLES", default)?;
    if samples == 0 {
        return Err("VOCAL_OFFLINE_WINDOW_SAMPLES must be positive".into());
    }
    Ok(samples)
}
