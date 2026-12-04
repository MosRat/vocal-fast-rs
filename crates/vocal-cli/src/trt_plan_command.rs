use crate::cli_error::CliResult;
#[cfg(feature = "tensorrt-rtx")]
use crate::{cli_logging, read_f32_audio};
use std::path::PathBuf;
#[cfg(feature = "tensorrt-rtx")]
use std::{fs, io::Read, time::Instant};
#[cfg(not(feature = "tensorrt-rtx"))]
use vocal_engine::tensorrt::{
    TensorRtCompiler, TensorRtGraphOptions, TrtExecCompiler, build_rvc_graph,
};
use vocal_model::load_cache;

#[allow(clippy::needless_return, clippy::field_reassign_with_default)]
pub(super) fn compile_trt(cache: PathBuf, output: PathBuf, onnx: Option<PathBuf>) -> CliResult<()> {
    #[cfg(feature = "tensorrt-rtx")]
    {
        let mut options = vocal_tensorrt::TensorRtConfig::from_env()?.build;
        options.output = output;
        let builder = vocal_tensorrt::NativeTensorRtBuilder::new(options);
        let path = match onnx {
            Some(onnx) => builder.compile_onnx_file(onnx)?,
            None => builder.compile_vfrm(vocal_model::load_voice_cache_shared(cache)?.as_ref())?,
        };
        println!(
            "compiled {} with TensorRT-RTX native builder",
            path.display()
        );
        return Ok(());
    }
    #[cfg(not(feature = "tensorrt-rtx"))]
    {
        let package = load_cache(cache)?;
        let graph = build_rvc_graph(&package, TensorRtGraphOptions::default())?;
        let mut compiler = TrtExecCompiler::discover()
            .ok_or("trtexec was not found; install TensorRT or set VOCAL_TRTEXEC to its path")?;
        if let Some(onnx) = onnx {
            compiler = compiler.with_onnx(onnx);
        }
        let report = compiler.compile(&graph, &output)?;
        println!(
            "compiled {} using {}; graph={}",
            report.engine_path.as_ref().map_or_else(
                || "descriptor-only".to_owned(),
                |path| path.display().to_string()
            ),
            report.compiler,
            report.graph_path.display()
        );
        Ok(())
    }
}

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn compile_hubert_trt(cache: PathBuf, output: PathBuf) -> CliResult<()> {
    let package = load_cache(cache)?;
    let mut options = vocal_tensorrt::TensorRtConfig::from_env()?.build;
    options.output = output;
    let path = vocal_tensorrt::NativeTensorRtBuilder::new(options).compile_hubert_vfrm(&package)?;
    println!("compiled native HuBERT plan {}", path.display());
    Ok(())
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn compile_hubert_trt(_cache: PathBuf, _output: PathBuf) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn test_hubert_trt(plan: PathBuf, input: PathBuf) -> CliResult<()> {
    let trt_config = vocal_tensorrt::TensorRtConfig::from_env()?;
    let samples = read_f32_audio(&input)?;
    let runtime = vocal_tensorrt::Runtime::shared(&plan)?;
    let mut context = vocal_tensorrt::OwnedContext::create(runtime)?;
    let stream = vocal_tensorrt::CudaStream::new()?;
    let waveform = vocal_tensorrt::CudaBuffer::new(samples.len() * 4)?;
    let max_frames = (samples.len() / 320).saturating_add(8);
    let features = vocal_tensorrt::CudaBuffer::new(max_frames * 768 * 4)?;
    let bytes = samples
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    waveform.upload_bytes(&bytes)?;
    context.set_input_shape("waveform", &[1, samples.len() as i64])?;
    // SAFETY: the allocation covers the configured tensor and outlives stream synchronization.
    unsafe { context.set_tensor_address("waveform", waveform.device_ptr()) }?;
    // SAFETY: the allocation covers the configured tensor and outlives stream synchronization.
    unsafe { context.set_tensor_address("features", features.device_ptr()) }?;
    let start = Instant::now();
    context.enqueue_named(&stream, Some("rvc.hubert.native"))?;
    stream.synchronize()?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let shape = context.tensor_shape("features")?;
    let count = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d as usize))
        .ok_or("feature shape overflow")?;
    let mut raw = vec![0_u8; count * 4];
    features.download_bytes(&mut raw)?;
    let values = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect::<Vec<_>>();
    if let Some(path) = trt_config.diagnostics.dump_hubert {
        fs::write(path, &raw)?;
    }
    let finite = values.iter().all(|v| v.is_finite());
    println!(
        "{}",
        serde_json::json!({"plan": plan, "input_samples": samples.len(), "shape": shape, "latency_ms": elapsed_ms, "finite": finite, "mean_abs": values.iter().map(|v| v.abs() as f64).sum::<f64>() / values.len().max(1) as f64})
    );
    if !finite {
        return Err("native HuBERT produced non-finite features".into());
    }
    Ok(())
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn test_hubert_trt(_plan: PathBuf, _input: PathBuf) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn test_trt(plan: PathBuf, cache: Option<PathBuf>) -> CliResult<()> {
    let trt_config = vocal_tensorrt::TensorRtConfig::from_env()?;
    let runtime = vocal_tensorrt::Runtime::shared(&plan)?;
    let mut context = vocal_tensorrt::OwnedContext::create(runtime)?;
    let stream = vocal_tensorrt::CudaStream::new()?;
    let Some(cache) = cache else {
        let buffer = vocal_tensorrt::CudaBuffer::new(4096)?;
        println!(
            "loaded {} and created TensorRT execution context; CUDA allocation={} bytes",
            plan.display(),
            buffer.bytes
        );
        return Ok(());
    };
    let package = vocal_model::load_voice_cache_shared(cache)?;
    let config = package
        .rvc_synth_config()?
        .ok_or("cache has no rvc_synth config")?;
    let frames = i64::try_from(trt_config.run.test_frames)?;
    let up = config
        .upsample_rates
        .iter()
        .try_fold(1_i64, |value, rate| value.checked_mul(*rate as i64))
        .ok_or("upsample product overflow")?;
    let alloc = |elements: i64| -> CliResult<vocal_tensorrt::CudaBuffer> {
        let bytes = usize::try_from(elements.checked_mul(4).ok_or("buffer size overflow")?)?;
        let buffer = vocal_tensorrt::CudaBuffer::new(bytes)?;
        buffer.zero()?;
        Ok(buffer)
    };
    let feats = alloc(frames * config.feature_width as i64)?;
    let p_len = alloc(1)?;
    let sid = alloc(1)?;
    let rnd = alloc(config.latent_channels as i64 * frames)?;
    let pitch = config.uses_f0.then(|| alloc(frames)).transpose()?;
    let pitchf = config.uses_f0.then(|| alloc(frames)).transpose()?;
    let noise = config.uses_f0.then(|| alloc(frames * up)).transpose()?;
    let audio = alloc(frames * up + 4096)?;
    let feature_values = (0..(frames as usize * config.feature_width as usize))
        .map(|index| 0.02_f32 * ((index as f32) * 0.013).sin())
        .collect::<Vec<_>>();
    feats.upload_f32(&feature_values)?;
    let rnd_values = (0..(frames as usize * config.latent_channels as usize))
        .map(|index| 0.01_f32 * ((index as f32) * 0.017).cos())
        .collect::<Vec<_>>();
    rnd.upload_f32(&rnd_values)?;
    let length_bytes = (frames as i32).to_le_bytes();
    p_len.upload_bytes(&length_bytes)?;
    let sid_bytes = 0_i32.to_le_bytes();
    sid.upload_bytes(&sid_bytes)?;
    if let (Some(pitch), Some(pitchf)) = (&pitch, &pitchf) {
        let pitch_bytes = (0..frames)
            .flat_map(|_| 220_i32.to_le_bytes())
            .collect::<Vec<_>>();
        pitch.upload_bytes(&pitch_bytes)?;
        let pitchf_bytes = (0..frames)
            .flat_map(|_| 220.0_f32.to_le_bytes())
            .collect::<Vec<_>>();
        pitchf.upload_bytes(&pitchf_bytes)?;
    }
    if let Some(noise) = &noise {
        let noise_values = (0..(frames as usize * up as usize))
            .map(|index| 0.001_f32 * ((index as f32) * 0.011).sin())
            .collect::<Vec<_>>();
        noise.upload_f32(&noise_values)?;
    }
    tracing::debug!(target: cli_logging::LOG_TARGET, up, "test buffers allocated");
    context.set_input_shape("feats", &[1, frames, config.feature_width as i64])?;
    context.set_input_shape("rnd", &[1, config.latent_channels as i64, frames])?;
    if config.uses_f0 {
        context.set_input_shape("pitch", &[1, frames])?;
        context.set_input_shape("pitchf", &[1, frames])?;
        context.set_input_shape("nsf_noise", &[1, 1, frames * up])?;
    }
    tracing::debug!(target: cli_logging::LOG_TARGET, "test input shapes set");
    let mut addresses = vec![
        ("feats", &feats),
        ("p_len", &p_len),
        ("sid", &sid),
        ("rnd", &rnd),
        ("audio", &audio),
    ];
    if let (Some(pitch), Some(pitchf), Some(noise)) = (&pitch, &pitchf, &noise) {
        addresses.extend([("pitch", pitch), ("pitchf", pitchf), ("nsf_noise", noise)]);
    }
    for (name, buffer) in addresses {
        // SAFETY: the allocation covers the configured tensor and outlives stream synchronization.
        unsafe { context.set_tensor_address(name, buffer.device_ptr()) }?;
    }
    tracing::debug!(target: cli_logging::LOG_TARGET, "test tensor addresses set");
    let start = Instant::now();
    context.enqueue(&stream)?;
    tracing::debug!(target: cli_logging::LOG_TARGET, "test enqueue returned");
    stream.synchronize()?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut audio_bytes = vec![0_u8; audio.bytes];
    audio.download_bytes(&mut audio_bytes)?;
    let (audio_chunks, audio_remainder) = audio_bytes.as_chunks::<4>();
    let values = audio_chunks
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    if let Some(path) = trt_config.diagnostics.dump_audio {
        fs::write(path, &audio_bytes)?;
    }
    if !audio_remainder.is_empty() || values.iter().any(|sample| !sample.is_finite()) {
        return Err("native TensorRT output contains a non-finite sample".into());
    }
    let max_abs = values
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f32, f32::max);
    let mean_abs =
        values.iter().map(|value| value.abs() as f64).sum::<f64>() / values.len().max(1) as f64;
    println!(
        "{}",
        serde_json::json!({
            "plan": plan,
            "frames": frames,
            "upsample": up,
            "output_capacity_bytes": audio.bytes,
            "elapsed_ms": elapsed_ms,
            "finite": true,
            "max_abs": max_abs,
            "mean_abs": mean_abs
        })
    );
    Ok(())
}

#[cfg(feature = "tensorrt-rtx")]
struct BenchmarkInput {
    frames: i64,
    feature_width: i64,
    latent: i64,
    upsample: i64,
    feats: Vec<u8>,
    p_len: Vec<u8>,
    sid: Vec<u8>,
    rnd: Vec<u8>,
    pitch: Vec<u8>,
    pitchf: Vec<u8>,
    noise: Vec<u8>,
}

#[cfg(feature = "tensorrt-rtx")]
fn take_bytes<'a>(bytes: &mut &'a [u8], count: usize) -> CliResult<&'a [u8]> {
    if bytes.len() < count {
        return Err("benchmark input is truncated".into());
    }
    let (head, tail) = bytes.split_at(count);
    *bytes = tail;
    Ok(head)
}

#[cfg(feature = "tensorrt-rtx")]
fn read_benchmark_input(path: &PathBuf) -> CliResult<BenchmarkInput> {
    let mut raw = Vec::new();
    fs::File::open(path)?.read_to_end(&mut raw)?;
    let mut bytes = raw.as_slice();
    if take_bytes(&mut bytes, 8)? != b"VFRTEST1" {
        return Err("invalid benchmark input magic".into());
    }
    let read_u32 = |bytes: &mut &[u8]| -> CliResult<u32> {
        Ok(u32::from_le_bytes(take_bytes(bytes, 4)?.try_into()?))
    };
    let frames = i64::from(read_u32(&mut bytes)?);
    let feature_width = i64::from(read_u32(&mut bytes)?);
    let latent = i64::from(read_u32(&mut bytes)?);
    let upsample = i64::from(read_u32(&mut bytes)?);
    let _p_len = read_u32(&mut bytes)?;
    let _sid = read_u32(&mut bytes)?;
    if !(1..=2048).contains(&frames)
        || !(1..=4096).contains(&feature_width)
        || !(1..=4096).contains(&latent)
        || !(1..=4096).contains(&upsample)
    {
        return Err("benchmark dimensions are outside supported bounds".into());
    }
    let bytes_for = |elements: i64| -> CliResult<usize> {
        usize::try_from(elements.checked_mul(4).ok_or("benchmark size overflow")?)
            .map_err(|_| "benchmark size exceeds host usize".into())
    };
    let feats = take_bytes(&mut bytes, bytes_for(frames * feature_width)?)?.to_vec();
    let p_len = take_bytes(&mut bytes, 4)?.to_vec();
    let sid = take_bytes(&mut bytes, 4)?.to_vec();
    let rnd = take_bytes(&mut bytes, bytes_for(frames * latent)?)?.to_vec();
    let pitch = take_bytes(&mut bytes, bytes_for(frames)?)?.to_vec();
    let pitchf = take_bytes(&mut bytes, bytes_for(frames)?)?.to_vec();
    let noise = take_bytes(&mut bytes, bytes_for(frames * upsample)?)?.to_vec();
    if !bytes.is_empty() {
        return Err("benchmark input has trailing bytes".into());
    }
    Ok(BenchmarkInput {
        frames,
        feature_width,
        latent,
        upsample,
        feats,
        p_len,
        sid,
        rnd,
        pitch,
        pitchf,
        noise,
    })
}

#[cfg(feature = "tensorrt-rtx")]
pub(super) fn benchmark_trt(
    plan: PathBuf,
    input: PathBuf,
    output: PathBuf,
    iterations: usize,
) -> CliResult<()> {
    let trt_config = vocal_tensorrt::TensorRtConfig::from_env()?;
    if iterations == 0 {
        return Err("benchmark iterations must be positive".into());
    }
    let input = read_benchmark_input(&input)?;
    let runtime = vocal_tensorrt::Runtime::load(&plan)?;
    let mut context = runtime.context()?;
    let stream = vocal_tensorrt::CudaStream::new()?;
    let alloc = |bytes: usize| -> CliResult<vocal_tensorrt::CudaBuffer> {
        Ok(vocal_tensorrt::CudaBuffer::new(bytes.max(4))?)
    };
    let feats = alloc(input.feats.len())?;
    let p_len = alloc(input.p_len.len())?;
    let sid = alloc(input.sid.len())?;
    let rnd = alloc(input.rnd.len())?;
    let pitch = alloc(input.pitch.len())?;
    let pitchf = alloc(input.pitchf.len())?;
    let noise = alloc(input.noise.len())?;
    let debug_outputs = trt_config.diagnostics.debug_graph_outputs;
    let mut debug_buffers: Vec<(String, vocal_tensorrt::CudaBuffer, usize)> = Vec::new();
    let output_bytes = usize::try_from(
        input
            .frames
            .checked_mul(input.upsample)
            .and_then(|x| x.checked_mul(4))
            .ok_or("benchmark output size overflow")?,
    )?;
    let audio = alloc(output_bytes + 16 * 1024)?;
    for (buffer, bytes) in [
        (&feats, input.feats.as_slice()),
        (&p_len, input.p_len.as_slice()),
        (&sid, input.sid.as_slice()),
        (&rnd, input.rnd.as_slice()),
        (&pitch, input.pitch.as_slice()),
        (&pitchf, input.pitchf.as_slice()),
        (&noise, input.noise.as_slice()),
    ] {
        buffer.upload_bytes(bytes)?;
    }
    context.set_input_shape("feats", &[1, input.frames, input.feature_width])?;
    context.set_input_shape("rnd", &[1, input.latent, input.frames])?;
    context.set_input_shape("pitch", &[1, input.frames])?;
    context.set_input_shape("pitchf", &[1, input.frames])?;
    context.set_input_shape("nsf_noise", &[1, 1, input.frames * input.upsample])?;
    if debug_outputs {
        let names = [
            "encoder_z",
            "flow_z",
            "nsf_source",
            "decoder_pre",
            "decoder_up_0",
            "decoder_noise_0",
            "decoder_res_0",
            "decoder_up_1",
            "decoder_noise_1",
            "decoder_res_1",
            "decoder_up_2",
            "decoder_noise_2",
            "decoder_res_2",
            "decoder_up_3",
            "decoder_noise_3",
            "decoder_res_3",
            "audio_pre_tanh",
            "decoder_post_input",
        ];
        for name in names {
            let shape = context.tensor_shape(name)?;
            let elements = shape
                .iter()
                .try_fold(1_usize, |acc, dimension| {
                    usize::try_from(*dimension)
                        .ok()
                        .and_then(|value| acc.checked_mul(value))
                })
                .ok_or_else(|| format!("invalid debug output shape for {name}"))?;
            let bytes = elements
                .checked_mul(4)
                .ok_or("debug output size overflow")?;
            debug_buffers.push((name.to_owned(), alloc(bytes)?, bytes));
        }
    }
    for (name, buffer) in [
        ("feats", &feats),
        ("p_len", &p_len),
        ("sid", &sid),
        ("rnd", &rnd),
        ("pitch", &pitch),
        ("pitchf", &pitchf),
        ("nsf_noise", &noise),
        ("audio", &audio),
    ] {
        // SAFETY: the allocation covers the configured tensor and outlives stream synchronization.
        unsafe { context.set_tensor_address(name, buffer.device_ptr()) }?;
    }
    for (name, buffer, _) in &debug_buffers {
        // SAFETY: the allocation covers the configured tensor and outlives stream synchronization.
        unsafe { context.set_tensor_address(name, buffer.device_ptr()) }?;
    }
    for _ in 0..5 {
        context.enqueue(&stream)?;
        stream.synchronize()?;
    }
    let mut timings = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        context.enqueue(&stream)?;
        stream.synchronize()?;
        timings.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let mut sorted = timings.clone();
    sorted.sort_by(f64::total_cmp);
    let percentile = |fraction: f64| -> f64 {
        let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
        sorted[index]
    };
    let mean = timings.iter().sum::<f64>() / timings.len() as f64;
    let mut output_bytes_host = vec![0_u8; output_bytes];
    audio.download_bytes(&mut output_bytes_host)?;
    fs::write(&output, output_bytes_host)?;
    for (name, buffer, bytes) in &debug_buffers {
        let mut values = vec![0_u8; *bytes];
        buffer.download_bytes(&mut values)?;
        fs::write(output.with_extension(format!("{name}.f32")), &values)?;
    }
    let max_ms = sorted
        .last()
        .copied()
        .ok_or("benchmark produced no timing samples")?;
    println!(
        "{}",
        serde_json::json!({
            "backend": "tensorrt-rtx-native",
            "frames": input.frames,
            "output_samples": input.frames * input.upsample,
            "iterations": iterations,
            "mean_ms": mean,
            "median_ms": percentile(0.50),
            "p95_ms": percentile(0.95),
            "min_ms": sorted[0],
            "max_ms": max_ms,
            "debug_outputs": debug_outputs,
        })
    );
    Ok(())
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn test_trt(_plan: PathBuf, _cache: Option<PathBuf>) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}

#[cfg(not(feature = "tensorrt-rtx"))]
pub(super) fn benchmark_trt(
    _plan: PathBuf,
    _input: PathBuf,
    _output: PathBuf,
    _iterations: usize,
) -> CliResult<()> {
    Err("TensorRT-RTX feature is disabled; rebuild with --features tensorrt-rtx".into())
}
