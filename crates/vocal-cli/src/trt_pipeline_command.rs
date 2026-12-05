use crate::cli_error::CliResult;
#[cfg(feature = "tensorrt-rtx")]
use crate::read_f32_audio;
use std::path::PathBuf;
#[cfg(feature = "tensorrt-rtx")]
use std::{fs, time::Instant};
#[cfg(feature = "tensorrt-rtx")]
use vocal_audio::write_wav_pcm16;

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn compile_trt_pipeline(
    cache: PathBuf,
    hubert: PathBuf,
    rmvpe: PathBuf,
    output: PathBuf,
) -> CliResult<()> {
    let package = vocal_model::load_voice_cache_shared(cache)?;
    let trt_config = vocal_tensorrt::TensorRtConfig::from_env()?;
    let profile = trt_config.profile.clone();
    let artifacts = vocal_tensorrt::RvcTrtPipelineArtifacts::compile_with_config_and_progress(
        &trt_config,
        &package,
        hubert,
        rmvpe,
        &output,
        |stage| {
            if stage.finished {
                println!(
                    "{}: {} ({:.0} ms), {}/{}",
                    stage.name,
                    if stage.cache_hit {
                        "reused"
                    } else {
                        "compiled"
                    },
                    stage.elapsed_ms,
                    stage.completed,
                    stage.total
                );
            }
        },
    )?;
    let manifest = output.join("pipeline.json");
    fs::write(&manifest, serde_json::to_vec_pretty(&artifacts)?)?;
    println!(
        "compiled HuBERT/RMVPE/frontend/Synth plans; samples=[{}..={}..={}], hubert=[{}..={}..={}], pitch=[{}..={}..={}], rvc=[{}..={}..={}], synth=[{}..={}..={}]; manifest={}",
        profile.min_samples,
        profile.opt_samples,
        profile.max_samples,
        profile.min_hubert_frames,
        profile.opt_hubert_frames,
        profile.max_hubert_frames,
        profile.min_pitch_frames,
        profile.opt_pitch_frames,
        profile.max_pitch_frames,
        profile.min_rvc_frames,
        profile.opt_rvc_frames,
        profile.max_rvc_frames,
        profile.min_synth_frames,
        profile.opt_synth_frames,
        profile.max_synth_frames,
        manifest.display()
    );
    Ok(())
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn compile_trt_pipeline(
    _cache: PathBuf,
    _hubert: PathBuf,
    _rmvpe: PathBuf,
    _output: PathBuf,
) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}

#[cfg(feature = "tensorrt-rtx")]
struct BenchmarkInputs {
    artifacts: vocal_tensorrt::RvcTrtPipelineArtifacts,
    synth: vocal_model::RvcSynthConfig,
    retrieval: Option<vocal_model::RetrievalIndex>,
    samples: Vec<f32>,
}

#[cfg(feature = "tensorrt-rtx")]
impl BenchmarkInputs {
    fn load(artifacts_path: &std::path::Path, cache: PathBuf, input: PathBuf) -> CliResult<Self> {
        let artifacts = serde_json::from_slice(&fs::read(artifacts_path)?)?;
        let package = vocal_model::load_voice_cache_shared(cache)?;
        let synth = package
            .rvc_synth_config()?
            .ok_or("cache has no rvc_synth config")?;
        let samples = read_f32_audio(&input)?;
        let retrieval = vocal_model::RetrievalIndex::from_package(&package)?;
        Ok(Self {
            artifacts,
            synth,
            retrieval,
            samples,
        })
    }

    fn open_pipeline(
        &self,
        config: &vocal_tensorrt::TensorRtConfig,
    ) -> CliResult<vocal_tensorrt::RvcTrtPipeline> {
        let mut pipeline = vocal_tensorrt::RvcTrtPipeline::load_with_runtime_config_and_retrieval(
            &self.artifacts,
            self.synth.clone(),
            config.runtime.clone(),
            config.diagnostics.clone(),
            self.retrieval.as_ref(),
        )?;
        pipeline.set_retrieval_ratio(crate::cli_config::retrieval_ratio_from_env()?)?;
        Ok(pipeline)
    }
}

#[cfg(feature = "tensorrt-rtx")]
fn measure_pipeline_runs(
    pipeline: &mut vocal_tensorrt::RvcTrtPipeline,
    samples: &[f32],
    realtime_f0: bool,
    advance: usize,
    warmups: usize,
    iterations: usize,
) -> CliResult<Vec<vocal_tensorrt::RvcTrtOutput>> {
    let mut run = || {
        if realtime_f0 {
            pipeline.process_realtime(samples, 0, advance)
        } else {
            pipeline.process(samples, 0)
        }
    };
    for _ in 0..warmups {
        run()?;
    }
    Ok((0..iterations).map(|_| run()).collect::<Result<_, _>>()?)
}

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn test_trt_pipeline(
    artifacts_path: PathBuf,
    cache: PathBuf,
    input: PathBuf,
    nsight_profile: bool,
) -> CliResult<()> {
    let inputs = BenchmarkInputs::load(&artifacts_path, cache, input)?;
    let mut trt_config = vocal_tensorrt::TensorRtConfig::from_env()?;
    let diagnostics = &mut trt_config.diagnostics;
    // Nsight runs intentionally measure the production path without host
    // debug copies, while retaining the typed runtime graph policy.
    diagnostics.debug_intermediates &= !nsight_profile;
    diagnostics.layer_profile &= !nsight_profile;
    if nsight_profile {
        if trt_config.run.iterations == 1 {
            trt_config.run.iterations = 100;
        }
        if trt_config.run.warmup == 0 {
            trt_config.run.warmup = 10;
        }
    }
    let debug_intermediates = diagnostics.debug_intermediates;
    let profile_layers = diagnostics.layer_profile;
    let run_config = &trt_config.run;
    let mut pipeline = inputs.open_pipeline(&trt_config)?;
    // Intermediate D2H copies are opt-in for parity diagnostics. Nsight mode
    // keeps all activations device-resident and measures the production path.
    pipeline.enable_debug_intermediates(debug_intermediates);
    if profile_layers {
        pipeline.enable_layer_profiling(true);
    }
    let iterations = run_config.iterations;
    let warmups = run_config.warmup;
    let realtime_f0 = run_config.realtime_f0;
    let realtime_advance = run_config
        .realtime_advance_frames
        .unwrap_or((inputs.samples.len() / 160).clamp(1, 25));
    let results = measure_pipeline_runs(
        &mut pipeline,
        &inputs.samples,
        realtime_f0,
        realtime_advance,
        warmups,
        iterations,
    )?;
    let result = results.last().ok_or("pipeline produced no result")?;
    let debug_path = artifacts_path.with_file_name("trt-debug.json");
    if debug_intermediates {
        fs::write(
            &debug_path,
            serde_json::to_vec(&serde_json::json!({
                "hubert_frames": result.hubert_frames, "pitch_frames": result.pitch_frames,
                "rvc_frames": result.rvc_frames, "synth_frames": result.synth_frames,
                "hubert_features": result.hubert_features,
                "rvc_features": result.rvc_features, "pitchf": result.pitchf,
                "aligned_pitchf": result.aligned_pitchf, "pitch": result.pitch,
                "synth_random": result.synth_random, "synth_noise": result.synth_noise,
                "valid_synth_frames": result.valid_synth_frames,
                "synth_skip_head": result.synth_skip_head,
                "synth_output_frames": result.synth_output_frames,
                "rmvpe_mel": result.rmvpe_mel, "rmvpe_gru": result.rmvpe_gru,
                "rmvpe_bottleneck": result.rmvpe_bottleneck,
                "rmvpe_unet": result.rmvpe_unet,
                "rmvpe_logits": result.rmvpe_logits,
                "audio": result.audio,
            }))?,
        )?;
    }
    let mean_total = results.iter().map(|r| r.timings.total_ms).sum::<f64>() / iterations as f64;
    println!(
        "{}",
        serde_json::json!({
            "iterations": iterations, "mean_total_ms": mean_total,
            "input_samples": inputs.samples.len(), "hubert_frames": result.hubert_frames,
            "pitch_frames": result.pitch_frames, "rvc_frames": result.rvc_frames,
            "synth_frames": result.synth_frames,
            "output_samples": result.audio.len(), "timings_ms": {
                "upload": result.timings.upload_ms, "hubert": result.timings.hubert_enqueue_ms,
                "retrieval": result.timings.retrieval_enqueue_ms,
                "rmvpe": result.timings.rmvpe_enqueue_ms, "frontend": result.timings.frontend_enqueue_ms,
                "synth": result.timings.synth_enqueue_ms, "total": result.timings.total_ms,
            },
            "warmups": warmups, "nsight_profile": nsight_profile,
            "realtime_f0": realtime_f0, "realtime_advance_frames": realtime_advance,
            "cuda_graph": pipeline.cuda_graph_stats(),
            "debug_intermediates": debug_intermediates,
            "layer_profile": if profile_layers { serde_json::to_value(pipeline.layer_timings())? } else { serde_json::Value::Null }
        })
    );
    if debug_intermediates {
        println!("debug tensors written to {}", debug_path.display());
    }
    Ok(())
}

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn run_trt_pipeline(
    artifacts_path: PathBuf,
    cache: PathBuf,
    input: PathBuf,
    output: PathBuf,
) -> CliResult<()> {
    let artifacts: vocal_tensorrt::RvcTrtPipelineArtifacts =
        serde_json::from_slice(&fs::read(&artifacts_path)?)?;
    if artifacts.synth_tail_mode {
        return Err("run-trt-pipeline concatenates full contexts, but this artifact emits only a realtime tail; use model run-pipeline tensorrt <model.vfr> <input.wav> <output.wav> <pipeline.json> for streaming audio".into());
    }
    let package = vocal_model::load_voice_cache_shared(cache)?;
    let synth_config = package
        .rvc_synth_config()?
        .ok_or("cache has no rvc_synth config")?;
    let samples = read_f32_audio(&input)?;
    if samples.is_empty() {
        return Err("offline input contains no samples".into());
    }
    let trt_config = vocal_tensorrt::TensorRtConfig::from_env()?;
    let retrieval = vocal_model::RetrievalIndex::from_package(&package)?;
    let mut pipeline = vocal_tensorrt::RvcTrtPipeline::load_with_runtime_config_and_retrieval(
        &artifacts,
        synth_config.clone(),
        trt_config.runtime,
        trt_config.diagnostics,
        retrieval.as_ref(),
    )?;
    pipeline.set_retrieval_ratio(crate::cli_config::retrieval_ratio_from_env()?)?;
    let profile = artifacts.profile;
    let min_samples = profile.min_samples.max(160) as usize;
    let max_samples = profile.max_samples.max(min_samples as i32) as usize;
    let preferred_samples = profile.opt_samples.max(min_samples as i32) as usize;
    let mut output_audio = Vec::new();
    let mut input_offset = 0usize;
    let started = Instant::now();
    let mut windows = 0usize;
    while input_offset < samples.len() {
        let remaining = samples.len() - input_offset;
        let source_len = remaining.min(max_samples);
        let aligned_len = round_up_audio_samples(source_len, 160);
        let window_len = if aligned_len < min_samples {
            preferred_samples.max(aligned_len)
        } else {
            aligned_len.min(max_samples)
        };
        let valid_len = source_len.min(window_len);
        let mut window = vec![0.0f32; window_len];
        window[..valid_len].copy_from_slice(&samples[input_offset..input_offset + valid_len]);
        let result = pipeline.process(&window, 0)?;
        let keep = if valid_len < window_len {
            result.audio.len().saturating_mul(valid_len) / window_len
        } else {
            result.audio.len()
        };
        output_audio.extend_from_slice(&result.audio[..keep]);
        input_offset += source_len;
        windows += 1;
    }
    write_wav_pcm16(&output, synth_config.sample_rate, &output_audio)
        .map_err(|error| format!("write output WAV {}: {error}", output.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "input": input,
            "output": output,
            "input_samples_16k": samples.len(),
            "output_samples": output_audio.len(),
            "output_sample_rate": synth_config.sample_rate,
            "windows": windows,
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
            "cuda_graph": pipeline.cuda_graph_stats(),
        })
    );
    Ok(())
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn run_trt_pipeline(
    _artifacts: PathBuf,
    _cache: PathBuf,
    _input: PathBuf,
    _output: PathBuf,
) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}

#[cfg(feature = "tensorrt-rtx")]
fn round_up_audio_samples(samples: usize, hop: usize) -> usize {
    samples
        .saturating_add(hop.saturating_sub(1))
        .checked_div(hop)
        .unwrap_or(0)
        .saturating_mul(hop)
}

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn compare_trt_pipeline(
    artifacts_path: PathBuf,
    cache: PathBuf,
    input: PathBuf,
    requested_iterations: Option<usize>,
) -> CliResult<()> {
    let inputs = BenchmarkInputs::load(&artifacts_path, cache, input)?;
    let base_config = vocal_tensorrt::TensorRtConfig::from_env()?;
    let warmups = base_config.run.warmup.max(3);
    let iterations = requested_iterations
        .unwrap_or(base_config.run.iterations.max(20))
        .max(1);
    let realtime_f0 = base_config.run.realtime_f0;
    let realtime_advance = base_config
        .run
        .realtime_advance_frames
        .unwrap_or((inputs.samples.len() / 160).clamp(1, 25));
    let modes = [
        vocal_tensorrt::GraphReplayMode::NativeSubgraphs,
        vocal_tensorrt::GraphReplayMode::WholePipeline,
        vocal_tensorrt::GraphReplayMode::HybridSubgraphs,
    ];
    let mut baseline_audio: Option<Vec<f32>> = None;
    let mut reports = Vec::with_capacity(modes.len());

    for mode in modes {
        let mut config = base_config.clone();
        config.runtime.graph_mode = mode;
        // Keep the legacy fields explicit so this command also exercises the
        // compatibility resolver used by older embedding callers.
        config.runtime.cuda_graph = true;
        config.runtime.native_cuda_graph = mode == vocal_tensorrt::GraphReplayMode::NativeSubgraphs;
        config.diagnostics.debug_intermediates = false;
        config.diagnostics.layer_profile = false;
        let mut pipeline = inputs.open_pipeline(&config)?;
        let mut outputs = measure_pipeline_runs(
            &mut pipeline,
            &inputs.samples,
            realtime_f0,
            realtime_advance,
            warmups,
            iterations,
        )?;
        let result = outputs.pop().ok_or("graph comparison produced no result")?;
        let audio = result.audio.clone();
        let delta = baseline_audio
            .as_deref()
            .map(|reference| audio_delta(reference, &audio))
            .unwrap_or(serde_json::Value::Null);
        if baseline_audio.is_none() {
            baseline_audio = Some(audio.clone());
        }
        let mean = |select: fn(&vocal_tensorrt::RvcTrtOutput) -> f64| {
            outputs
                .iter()
                .map(select)
                .chain(std::iter::once(select(&result)))
                .sum::<f64>()
                / iterations as f64
        };
        reports.push(serde_json::json!({
            "mode": mode,
            "iterations": iterations,
            "warmups": warmups,
            "mean_total_ms": mean(|r| r.timings.total_ms),
            "mean_stage_ms": {
                "upload": mean(|r| r.timings.upload_ms),
                "hubert": mean(|r| r.timings.hubert_enqueue_ms),
                "retrieval": mean(|r| r.timings.retrieval_enqueue_ms),
                "rmvpe": mean(|r| r.timings.rmvpe_enqueue_ms),
                "frontend": mean(|r| r.timings.frontend_enqueue_ms),
                "synth": mean(|r| r.timings.synth_enqueue_ms),
            },
            "output_samples": audio.len(),
            "rvc_frames": result.rvc_frames,
            "synth_frames": result.synth_frames,
            "output_delta_vs_native": delta,
            "cuda_graph": pipeline.cuda_graph_stats(),
        }));
    }

    println!(
        "{}",
        serde_json::json!({
            "input_samples": inputs.samples.len(),
            "realtime_f0": realtime_f0,
            "realtime_advance_frames": realtime_advance,
            "comparison": reports,
        })
    );
    Ok(())
}

#[cfg(feature = "tensorrt-rtx")]
fn audio_delta(reference: &[f32], candidate: &[f32]) -> serde_json::Value {
    let count = reference.len().min(candidate.len());
    if count == 0 {
        return serde_json::json!({
            "reference_samples": reference.len(),
            "candidate_samples": candidate.len(),
            "max_abs": null,
            "rmse": null,
            "cosine": null,
        });
    }
    let mut max_abs = 0.0_f64;
    let mut squared = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut reference_norm = 0.0_f64;
    let mut candidate_norm = 0.0_f64;
    for (&lhs, &rhs) in reference.iter().zip(candidate).take(count) {
        let lhs = lhs as f64;
        let rhs = rhs as f64;
        let difference = (lhs - rhs).abs();
        max_abs = max_abs.max(difference);
        squared += difference * difference;
        dot += lhs * rhs;
        reference_norm += lhs * lhs;
        candidate_norm += rhs * rhs;
    }
    let cosine = if reference_norm > 0.0 && candidate_norm > 0.0 {
        dot / (reference_norm.sqrt() * candidate_norm.sqrt())
    } else {
        0.0
    };
    serde_json::json!({
        "reference_samples": reference.len(),
        "candidate_samples": candidate.len(),
        "compared_samples": count,
        "max_abs": max_abs,
        "rmse": (squared / count as f64).sqrt(),
        "cosine": cosine,
    })
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn test_trt_pipeline(
    _artifacts: PathBuf,
    _cache: PathBuf,
    _input: PathBuf,
    _nsight_profile: bool,
) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn compare_trt_pipeline(
    _artifacts: PathBuf,
    _cache: PathBuf,
    _input: PathBuf,
    _iterations: Option<usize>,
) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}
