use std::{env, fs, path::PathBuf, process::ExitCode};
use vocal_audio::{AudioRing, StreamConfig, read_wav};
use vocal_engine::tensorrt::{TensorRtGraphOptions, build_rvc_graph};
use vocal_model::{
    ACOUSTIC_TENSOR_SCHEMA, load_cache, load_directory, load_manifest, load_rvc_directory,
    load_rvc_onnx, load_rvc_pth, write_cache,
};
use vocal_runtime::{RuntimeBackend, RuntimeConfig, RuntimeContext};
use vocal_types::{AudioChunk, AudioFormat, ModelDescriptor};

// Keep allocation policy at the executable boundary. Library crates remain
// allocator-neutral so embedders can choose their own heap implementation.
#[cfg(windows)]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod cli_config;
mod cli_error;
mod cli_logging;
mod cli_state;
mod trt_pipeline_command;
use trt_pipeline_command::{
    compare_trt_pipeline, compile_trt_pipeline, run_trt_pipeline, test_trt_pipeline,
};
mod streaming_command;
use streaming_command::{prepare_dml, run_offline_pipeline, run_streaming_pipeline};
mod trt_plan_command;
use trt_plan_command::{benchmark_trt, compile_hubert_trt, compile_trt, test_hubert_trt, test_trt};
mod model_command;
mod obs_command;
mod offline_command;

use cli_config::CliConfig;
use cli_error::CliResult;
use cli_state::CliStatus;

fn usage() {
    eprintln!(
        "vocal-fast baseline\n\nCommands:\n  doctor\n  model inspect <manifest.json>\n  model inspect-acoustic <model.vfrm>\n  model compile-hubert-trt <hubert.vfrm> <output.plan>\n  model test-hubert-trt <plan> <input.wav|input.f32>\n  model inspect-cache <model.vfr>\n  model pack <model-dir> <manifest.json> <output.vfr>\n  model pack-rvc <model-dir> <manifest.json> <output.vfr>\n  model convert-pth <manifest.json> <checkpoint.pth> <output.vfr>\n  model convert-onnx <manifest.json> <model.onnx> <output.vfr>\n  model build-graph <model.vfr> <output.graph.json>\n  model compile-trt <model.vfr> <output.plan> [source.onnx]\n  model compile-trt-pipeline <model.vfr> <hubert.onnx> <rmvpe.onnx> <output-dir>\n  model test-trt-pipeline <pipeline.json> <model.vfr> <input.wav|input.f32>\n  model run-trt-pipeline <pipeline.json> <model.vfr> <input.wav|input.f32> <output.wav>\n  model test-pipeline <passthrough|cpu|tensorrt|directml> <model.vfr> <input.wav|input.f32> [pipeline.json]\n  model run-pipeline <passthrough|cpu|tensorrt|directml> <model.vfr> <input.wav|input.f32> <output.wav> [pipeline.json]\n  model profile-trt-pipeline <pipeline.json> <model.vfr> <input.wav|input.f32>\n  model compare-trt-pipeline <pipeline.json> <model.vfr> <input.wav|input.f32> [iterations]\n  model test-trt <output.plan> [model.vfr]\n  demo [blocks]\n"
    );
    eprintln!(
        "  model convert <input.pth|onnx> <output.vfrm> [--manifest file] [--index file] [--name name] [--id id] [--source url] [--provenance json] [--library-info json]\n  model bundle <synth.vfrm> <hubert.vfrm> <rmvpe.vfrm> <output.vfrm>\n  model describe <model.vfrm>\n  model verify <model.vfrm>"
    );
    eprintln!("  model benchmark-trt <output.plan> <input.vin> <output.bin> [iterations]");
    eprintln!(
        "  model prepare-dml <synth.vfr> <hubert.vfr> <rmvpe.vfr> <sources.json> [11200|44960]"
    );
    eprintln!("  model run-pipeline directml <synth.vfr> <input.wav> <output.wav> <sources.json>");
    eprintln!(
        "  model run-streaming-pipeline <backend> <model.vfr> <input.wav|input.f32> <output.wav> [pipeline.json]"
    );
    eprintln!(
        "  obs status [--target <auto|programdata|dir>] [--json]\n  obs install [--target <auto|programdata|dir>] [--runtime-dir <dir>] [--elevate] [--json]\n  obs uninstall [--target <auto|programdata|dir>] [--elevate] [--json]"
    );
    eprintln!(
        "  run-pipeline uses native-rate Applio offline segments on DML/TRT; run-streaming-pipeline validates realtime callbacks"
    );
}

fn main() -> ExitCode {
    cli_logging::init();
    let args: Vec<String> = env::args().skip(1).collect();
    let command = args
        .first()
        .map(String::as_str)
        .unwrap_or("help")
        .to_owned();
    let mut status = CliStatus::default();
    status.start();
    cli_logging::command_started(&command);
    match run(args) {
        Ok(()) => {
            status.complete();
            cli_logging::command_finished(&command);
            ExitCode::SUCCESS
        }
        Err(error) => {
            status.fail();
            cli_logging::command_failed(&command, &error);
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Vec<String>) -> CliResult<()> {
    let cli_config = CliConfig::default();
    match args.as_slice() {
        [command, subcommand, arguments @ ..]
            if command == "obs"
                && matches!(subcommand.as_str(), "status" | "install" | "uninstall") =>
        {
            obs_command::run(subcommand, arguments)
        }
        [command, subcommand, arguments @ ..]
            if command == "model"
                && matches!(
                    subcommand.as_str(),
                    "convert" | "bundle" | "describe" | "verify"
                ) =>
        {
            model_command::run(subcommand, arguments)
        }
        [command] if command == "doctor" => doctor(),
        [command, subcommand, synth, hubert, rmvpe, output]
            if command == "model" && subcommand == "prepare-dml" =>
        {
            prepare_dml(
                synth.into(),
                hubert.into(),
                rmvpe.into(),
                output.into(),
                44960,
            )
        }
        [command, subcommand, synth, hubert, rmvpe, output, window]
            if command == "model" && subcommand == "prepare-dml" =>
        {
            prepare_dml(
                synth.into(),
                hubert.into(),
                rmvpe.into(),
                output.into(),
                window.parse()?,
            )
        }
        [command, subcommand, manifest] if command == "model" && subcommand == "inspect" => {
            inspect(PathBuf::from(manifest))
        }
        [command, subcommand, cache] if command == "model" && subcommand == "inspect-cache" => {
            inspect_cache(PathBuf::from(cache))
        }
        [command, subcommand, cache] if command == "model" && subcommand == "inspect-acoustic" => {
            inspect_acoustic(PathBuf::from(cache))
        }
        [command, subcommand, model_dir, manifest, output]
            if command == "model" && subcommand == "pack" =>
        {
            pack(model_dir.into(), manifest.into(), output.into())
        }
        [command, subcommand, model_dir, manifest, output]
            if command == "model" && subcommand == "pack-rvc" =>
        {
            pack_rvc(model_dir.into(), manifest.into(), output.into())
        }
        [command, subcommand, manifest, checkpoint, output]
        | [command, subcommand, _, manifest, checkpoint, output]
            if command == "model" && subcommand == "convert-pth" =>
        {
            convert_pth(manifest.into(), checkpoint.into(), output.into())
        }
        [command, subcommand, manifest, onnx, output]
        | [command, subcommand, _, manifest, onnx, output]
            if command == "model" && subcommand == "convert-onnx" =>
        {
            convert_onnx(manifest.into(), onnx.into(), output.into())
        }
        [command, subcommand, cache, output]
            if command == "model" && subcommand == "build-graph" =>
        {
            build_graph(cache.into(), output.into())
        }
        [command, subcommand, cache, output]
            if command == "model" && subcommand == "compile-trt" =>
        {
            compile_trt(cache.into(), output.into(), None)
        }
        [command, subcommand, cache, output]
            if command == "model" && subcommand == "compile-hubert-trt" =>
        {
            compile_hubert_trt(cache.into(), output.into())
        }
        [command, subcommand, plan, input]
            if command == "model" && subcommand == "test-hubert-trt" =>
        {
            test_hubert_trt(plan.into(), input.into())
        }
        [command, subcommand, cache, output, onnx]
            if command == "model" && subcommand == "compile-trt" =>
        {
            compile_trt(cache.into(), output.into(), Some(onnx.into()))
        }
        [command, subcommand, cache, hubert, rmvpe, output]
            if command == "model" && subcommand == "compile-trt-pipeline" =>
        {
            compile_trt_pipeline(cache.into(), hubert.into(), rmvpe.into(), output.into())
        }
        [command, subcommand, artifacts, cache, input]
            if command == "model" && subcommand == "test-trt-pipeline" =>
        {
            test_trt_pipeline(artifacts.into(), cache.into(), input.into(), false)
        }
        [command, subcommand, backend, cache, input]
            if command == "model" && subcommand == "test-pipeline" =>
        {
            run_offline_pipeline(backend, cache.into(), input.into(), None, None)
        }
        [command, subcommand, backend, cache, input, artifacts]
            if command == "model" && subcommand == "test-pipeline" =>
        {
            run_offline_pipeline(
                backend,
                cache.into(),
                input.into(),
                None,
                Some(artifacts.into()),
            )
        }
        [command, subcommand, backend, cache, input, output]
            if command == "model" && subcommand == "run-pipeline" =>
        {
            run_offline_pipeline(
                backend,
                cache.into(),
                input.into(),
                Some(output.into()),
                None,
            )
        }
        [
            command,
            subcommand,
            backend,
            cache,
            input,
            output,
            artifacts,
        ] if command == "model" && subcommand == "run-pipeline" => run_offline_pipeline(
            backend,
            cache.into(),
            input.into(),
            Some(output.into()),
            Some(artifacts.into()),
        ),
        [command, subcommand, artifacts, cache, input, output]
            if command == "model" && subcommand == "run-trt-pipeline" =>
        {
            run_trt_pipeline(artifacts.into(), cache.into(), input.into(), output.into())
        }
        [command, subcommand, backend, cache, input, output]
            if command == "model" && subcommand == "run-streaming-pipeline" =>
        {
            run_streaming_pipeline(
                backend,
                cache.into(),
                input.into(),
                Some(output.into()),
                None,
            )
        }
        [
            command,
            subcommand,
            backend,
            cache,
            input,
            output,
            artifacts,
        ] if command == "model" && subcommand == "run-streaming-pipeline" => {
            run_streaming_pipeline(
                backend,
                cache.into(),
                input.into(),
                Some(output.into()),
                Some(artifacts.into()),
            )
        }
        [command, subcommand, artifacts, cache, input]
            if command == "model" && subcommand == "profile-trt-pipeline" =>
        {
            test_trt_pipeline(artifacts.into(), cache.into(), input.into(), true)
        }
        [command, subcommand, artifacts, cache, input]
            if command == "model" && subcommand == "compare-trt-pipeline" =>
        {
            compare_trt_pipeline(artifacts.into(), cache.into(), input.into(), None)
        }
        [command, subcommand, artifacts, cache, input, iterations]
            if command == "model" && subcommand == "compare-trt-pipeline" =>
        {
            compare_trt_pipeline(
                artifacts.into(),
                cache.into(),
                input.into(),
                Some(iterations.parse()?),
            )
        }
        [command, subcommand, plan] if command == "model" && subcommand == "test-trt" => {
            test_trt(plan.into(), None)
        }
        [command, subcommand, plan, cache] if command == "model" && subcommand == "test-trt" => {
            test_trt(plan.into(), Some(cache.into()))
        }
        [command, subcommand, plan, input, output]
            if command == "model" && subcommand == "benchmark-trt" =>
        {
            benchmark_trt(
                plan.into(),
                input.into(),
                output.into(),
                cli_config.default_benchmark_iterations,
            )
        }
        [command, subcommand, plan, input, output, iterations]
            if command == "model" && subcommand == "benchmark-trt" =>
        {
            benchmark_trt(
                plan.into(),
                input.into(),
                output.into(),
                cli_config.benchmark_iterations(Some(iterations.parse()?)),
            )
        }
        [command] if command == "demo" => demo(cli_config.default_demo_blocks),
        [command, count] if command == "demo" => demo(count.parse()?),
        [] => {
            usage();
            Ok(())
        }
        [flag] if matches!(flag.as_str(), "--help" | "-h" | "help") => {
            usage();
            Ok(())
        }
        _ => {
            usage();
            Err("unrecognized command or invalid arguments".into())
        }
    }
}

fn read_f32_audio(path: &PathBuf) -> CliResult<Vec<f32>> {
    // Check only the 12-byte RIFF/WAVE header before deciding whether to
    // decode as WAV, avoiding reading the entire file twice into RAM.
    {
        use std::io::Read;
        let mut header = [0_u8; 12];
        let mut file = fs::File::open(path)?;
        if file.read_exact(&mut header).is_ok()
            && &header[..4] == b"RIFF"
            && &header[8..12] == b"WAVE"
        {
            return Ok(read_wav(path)
                .map_err(|error| format!("decode WAV {}: {error}", path.display()))?
                .mono_16k());
        }
    }
    let bytes = fs::read(path)?;
    if !bytes.len().is_multiple_of(4) {
        return Err("raw f32 input size must be a multiple of four bytes".into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

fn doctor() -> CliResult<()> {
    let config = StreamConfig::default();
    let ring = AudioRing::new(config)?;
    println!(
        "audio: ok ({} Hz, {} channel, {} frame blocks)",
        config.format.sample_rate, config.format.channels, config.block_frames
    );
    println!("engine: CPU RVC pipeline + passthrough baseline ready");
    println!("cache: VFRM v1 tensor container ready");
    println!("ring capacity: {} blocks", config.queue_blocks);
    drop(ring);
    Ok(())
}

fn inspect(path: PathBuf) -> CliResult<()> {
    let manifest = load_manifest(path)?;
    println!("{} ({})", manifest.display_name, manifest.id);
    println!(
        "architecture={} version={} sample_rate={}",
        manifest.architecture, manifest.version, manifest.sample_rate
    );
    println!(
        "weights={} index={}",
        manifest.model_file,
        manifest.index_file.as_deref().unwrap_or("none")
    );
    Ok(())
}

fn pack(model_dir: PathBuf, manifest_path: PathBuf, output: PathBuf) -> CliResult<()> {
    let manifest = load_manifest(&manifest_path)?;
    let package = load_directory(model_dir, manifest)?;
    write_cache(&output, &package)?;
    println!(
        "wrote {} bytes to {}",
        fs::metadata(&output)?.len(),
        output.display()
    );
    Ok(())
}

fn pack_rvc(model_dir: PathBuf, manifest_path: PathBuf, output: PathBuf) -> CliResult<()> {
    let package = load_rvc_directory(model_dir, load_manifest(manifest_path)?)?;
    write_cache(&output, &package)?;
    println!(
        "wrote {} typed tensors to {}",
        package.tensors.len(),
        output.display()
    );
    Ok(())
}

fn inspect_cache(path: PathBuf) -> CliResult<()> {
    let summary = vocal_model::read_cache_directory_summary(path)?;
    println!(
        "{} ({}) tensors={} bytes={}",
        summary.manifest.display_name,
        summary.manifest.id,
        summary.tensors.len(),
        summary
            .tensors
            .iter()
            .map(|tensor| tensor.bytes)
            .sum::<u64>()
    );
    if let Some(schema) = summary
        .metadata
        .get("canonical_schema")
        .and_then(serde_json::Value::as_str)
    {
        println!(
            "canonical_schema={} graph_schema={} tensor_map={}",
            schema,
            summary
                .metadata
                .get("graph_schema")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown"),
            summary
                .metadata
                .get("canonical_tensor_count")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0)
        );
    }
    for tensor in summary.tensors {
        println!(
            "  {} {:?} {:?} {} bytes",
            tensor.name, tensor.dtype, tensor.shape, tensor.bytes
        );
    }
    Ok(())
}

fn inspect_acoustic(path: PathBuf) -> CliResult<()> {
    let (config, summary) = vocal_model::validate_acoustic_file(path, None)?;
    let nodes = summary
        .metadata
        .get("nodes")
        .and_then(serde_json::Value::as_array)
        .map_or(0, Vec::len);
    let ops = summary
        .metadata
        .get("nodes")
        .and_then(serde_json::Value::as_array)
        .map(|nodes| {
            let mut counts = std::collections::BTreeMap::<String, usize>::new();
            for node in nodes {
                if let Some(op) = node.get("op").and_then(serde_json::Value::as_str) {
                    *counts.entry(op.to_owned()).or_default() += 1;
                }
            }
            counts
        })
        .unwrap_or_default();
    println!(
        "kind={} schema={} nodes={} tensors={} inputs={} outputs={}",
        config.kind.as_str(),
        ACOUSTIC_TENSOR_SCHEMA,
        nodes,
        summary.tensors.len(),
        config.inputs.len(),
        config.outputs.len()
    );
    println!("operators={}", serde_json::to_string(&ops)?);
    for port in config.inputs {
        println!("input {} {:?} dtype={}", port.name, port.shape, port.dtype);
    }
    for port in config.outputs {
        println!("output {} {:?} dtype={}", port.name, port.shape, port.dtype);
    }
    Ok(())
}

fn convert_pth(manifest_path: PathBuf, checkpoint: PathBuf, output: PathBuf) -> CliResult<()> {
    let package = load_rvc_pth(checkpoint, load_manifest(manifest_path)?)?;
    write_cache(&output, &package)?;
    println!(
        "converted {} tensors to {}",
        package.tensors.len(),
        output.display()
    );
    Ok(())
}

fn convert_onnx(manifest_path: PathBuf, onnx: PathBuf, output: PathBuf) -> CliResult<()> {
    let package = load_rvc_onnx(onnx, load_manifest(manifest_path)?)?;
    write_cache(&output, &package)?;
    println!(
        "converted {} ONNX initializers to {}",
        package.tensors.len(),
        output.display()
    );
    Ok(())
}

fn build_graph(cache: PathBuf, output: PathBuf) -> CliResult<()> {
    let package = load_cache(cache)?;
    let graph = build_rvc_graph(&package, TensorRtGraphOptions::default())?;
    graph.write_json(&output)?;
    println!("wrote {graph} to {}", output.display());
    Ok(())
}

fn demo(blocks: usize) -> CliResult<()> {
    let format = AudioFormat::MONO_16K;
    let context = RuntimeContext::new(RuntimeConfig {
        input_format: format,
        output_format: format,
        backend: RuntimeBackend::RvcCpu,
        ..RuntimeConfig::default()
    })?;
    context.load_model_descriptor(ModelDescriptor {
        id: "fixture".into(),
        display_name: "Fixture".into(),
        architecture: "rvc-v2".into(),
        sample_rate: format.sample_rate,
        version: "0.1".into(),
    })?;
    context.start_processing()?;
    for sequence in 0..blocks {
        let input = AudioChunk {
            format,
            samples: vec![0.0; 160],
            sequence: sequence as u64,
        };
        let _output = context.process(&input)?;
    }
    let snapshot = context.snapshot()?;
    println!(
        "processed {} blocks; metrics={:?}",
        blocks, snapshot.metrics
    );
    Ok(())
}
