use super::{RMVPE_REALTIME_SAMPLES, RvcTrtProfile, profile::realtime_crop_for_profile};
use crate::{
    NativeBuildError, NativeTensorRtBuilder, TensorRtConfig,
    options::{
        DispatchTune, NativeBuildOptions, OnnxProfileKind, PrecisionMode, default_tactic_sources,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use vocal_model::ModelPackage;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RvcTrtPipelineArtifacts {
    /// Older artifact manifests describe the v2 feature path.
    #[serde(default)]
    pub rvc_version: vocal_model::RvcVersion,
    pub hubert_plan: PathBuf,
    /// Compatibility alias for the full-window RMVPE plan. New manifests also
    /// carry the two fixed-shape plans below.
    pub rmvpe_plan: PathBuf,
    #[serde(default)]
    pub rmvpe_realtime_plan: Option<PathBuf>,
    #[serde(default)]
    pub rmvpe_full_plan: Option<PathBuf>,
    pub frontend_plan: PathBuf,
    pub synth_plan: PathBuf,
    pub profile: RvcTrtProfile,
    /// Exact realtime builds use a compile-time encoder/flow/decoder tail
    /// crop. Older manifests default to false and use the host compatibility
    /// crop after a full Synth decode.
    #[serde(default)]
    pub synth_tail_mode: bool,
    /// Typed precision used by the native HuBERT/RMVPE acoustic plans. Their
    /// public waveform/features/pitch bindings remain FP32 so the four-stage
    /// pipeline can reuse one Rust buffer ABI. A non-FP32 Synth plan uses
    /// mixed precision: FP32 encoder/flow and low-precision decoder.
    #[serde(default)]
    pub precision: PrecisionMode,
    #[serde(default)]
    pub hubert_precision: PrecisionMode,
    #[serde(default)]
    pub hubert_feature_precision: PrecisionMode,
    #[serde(default)]
    pub rmvpe_fft_mode: u8,
    /// Whether RMVPE plans consume the external cuFFT magnitude tensor.
    #[serde(default)]
    pub rmvpe_external_stft: bool,
    /// Whether the RMVPE plan exposes parity-only mel/U-Net/GRU/logit
    /// outputs. Runtime binding uses the manifest so a debug plan cannot be
    /// accidentally executed as a production plan (or vice versa).
    #[serde(default)]
    pub rmvpe_debug_outputs: bool,
    #[serde(default)]
    pub rmvpe_precision: PrecisionMode,
    #[serde(default)]
    pub rmvpe_encoder_precision: PrecisionMode,
    #[serde(default)]
    pub rmvpe_decoder_precision: PrecisionMode,
    #[serde(default)]
    pub rmvpe_stft_precision: PrecisionMode,
    #[serde(default)]
    pub rmvpe_gru_precision: PrecisionMode,
    #[serde(default)]
    pub rmvpe_logits_precision: PrecisionMode,
    #[serde(default)]
    pub synth_precision: PrecisionMode,
    #[serde(default)]
    pub synth_resblock_precision: PrecisionMode,
    #[serde(default)]
    pub synth_resblock_stage_mask: u32,
    #[serde(default)]
    pub synth_resblock_conv1_precision: PrecisionMode,
    #[serde(default)]
    pub synth_resblock_conv1_stage_mask: u32,
    #[serde(default)]
    pub synth_resblock_conv2_precision: PrecisionMode,
    #[serde(default)]
    pub synth_resblock_conv2_stage_mask: u32,
    #[serde(default)]
    pub synth_w8a16_conv2_mask: u64,
    #[serde(default)]
    pub synth_w8a8_conv1_mask: u64,
    #[serde(default)]
    pub synth_w8a8_conv2_mask: u64,
    #[serde(default = "crate::options::default_w8a8_activation_scale")]
    pub synth_w8a8_activation_scale: f32,
    #[serde(default)]
    pub synth_fuse_resblock_scale: bool,
    #[serde(default)]
    pub synth_polyphase_upsample: bool,
    #[serde(default)]
    pub synth_full_fp16: bool,
    #[serde(default = "crate::options::default_synth_fp16_input_scale")]
    pub synth_fp16_input_scale: f32,
    #[serde(default)]
    pub synth_fp16_residual_accum: bool,
    #[serde(default)]
    pub synth_fp16_source: bool,
    #[serde(default)]
    pub synth_fp16_noise: bool,
    #[serde(default)]
    pub synth_fp16_noise_stage_mask: u32,
    #[serde(default)]
    pub synth_fp16_coherent_stage_mask: u32,
    #[serde(default = "crate::options::default_synth_fp16_fp32_stage_mask")]
    pub synth_fp16_fp32_stage_mask: u32,
    #[serde(default)]
    pub synth_fp16_post: bool,
    #[serde(default)]
    pub dispatch_tune: DispatchTune,
    #[serde(default = "default_tactic_sources")]
    pub tactic_sources: u32,
    /// Whether the Synth graph was built with experimental static INT8
    /// weight Q/DQ nodes. This is recorded for reproducible benchmarking;
    /// runtime execution does not consult an environment variable.
    #[serde(default)]
    pub weight_int8: bool,
    /// Whether native acoustic and Synth plans used the fused Q/K/V path.
    #[serde(default)]
    pub fused_qkv: bool,
    /// Whether the RVC encoder used the optional fused Q/K/V Conv1d path.
    /// HuBERT fusion is recorded separately in `fused_qkv`.
    #[serde(default)]
    pub fused_rvc_qkv: bool,
}

/// Progress between native builder calls. A plan being compiled has no reliable time percentage.
#[derive(Clone, Copy, Debug)]
pub struct PlanBuildProgress {
    pub name: &'static str,
    pub completed: u32,
    pub total: u32,
    pub finished: bool,
    pub cache_hit: bool,
    pub elapsed_ms: f64,
}

impl RvcTrtPipelineArtifacts {
    /// Compile all five plans using one semantic configuration object.
    pub fn compile_with_config(
        config: &TensorRtConfig,
        package: &ModelPackage,
        hubert_onnx: impl AsRef<Path>,
        rmvpe_onnx: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
    ) -> Result<Self, NativeBuildError> {
        Self::compile_with_config_and_progress(
            config,
            package,
            hubert_onnx,
            rmvpe_onnx,
            output_dir,
            |_| {},
        )
    }

    /// Report actual plan boundaries without adding polling or work to the audio path.
    pub fn compile_with_config_and_progress(
        config: &TensorRtConfig,
        package: &ModelPackage,
        hubert_onnx: impl AsRef<Path>,
        rmvpe_onnx: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
        progress: impl FnMut(PlanBuildProgress),
    ) -> Result<Self, NativeBuildError> {
        let cache = crate::plan_cache::root();
        Self::compile_with_config_and_plan_cache(
            config,
            package,
            hubert_onnx,
            rmvpe_onnx,
            output_dir,
            cache.as_deref(),
            progress,
        )
    }

    /// Select a shared plan cache, or pass `None` for a reproducible cold build.
    /// The GUI and CLI use the same stage keys and integrity checks.
    pub fn compile_with_config_and_plan_cache(
        config: &TensorRtConfig,
        package: &ModelPackage,
        hubert_onnx: impl AsRef<Path>,
        rmvpe_onnx: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
        cache_directory: Option<&Path>,
        mut progress: impl FnMut(PlanBuildProgress),
    ) -> Result<Self, NativeBuildError> {
        Self::try_compile_with_config_and_plan_cache(
            config,
            package,
            hubert_onnx,
            rmvpe_onnx,
            output_dir,
            cache_directory,
            |event| {
                progress(event);
                Ok(())
            },
        )
    }

    /// A failed progress callback stops before starting the next native plan.
    /// A builder already in a driver call must return before it can be stopped.
    pub fn try_compile_with_config_and_plan_cache(
        config: &TensorRtConfig,
        package: &ModelPackage,
        hubert_onnx: impl AsRef<Path>,
        rmvpe_onnx: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
        cache_directory: Option<&Path>,
        progress: impl FnMut(PlanBuildProgress) -> Result<(), NativeBuildError>,
    ) -> Result<Self, NativeBuildError> {
        let mut build = config.build.clone();
        // Diagnostics are a separate public group, but these three switches
        // are materialized in the native plan and therefore need to reach the
        // builder when a Rust caller sets them directly.
        build.debug_outputs |= config.diagnostics.debug_graph_outputs;
        build.rmvpe_debug_outputs |= config.diagnostics.rmvpe_debug_outputs;
        build.log_build_options |= config.diagnostics.log_build_options;
        Self::compile_with_progress(
            build,
            package,
            [hubert_onnx.as_ref(), rmvpe_onnx.as_ref()],
            output_dir,
            config.profile.clone(),
            cache_directory,
            progress,
        )
    }

    pub fn compile(
        builder_options: NativeBuildOptions,
        package: &ModelPackage,
        hubert_onnx: impl AsRef<Path>,
        rmvpe_onnx: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
        profile: RvcTrtProfile,
    ) -> Result<Self, NativeBuildError> {
        let cache = crate::plan_cache::root();
        Self::compile_with_progress(
            builder_options,
            package,
            [hubert_onnx.as_ref(), rmvpe_onnx.as_ref()],
            output_dir,
            profile,
            cache.as_deref(),
            |_| Ok(()),
        )
    }

    fn compile_with_progress(
        mut builder_options: NativeBuildOptions,
        package: &ModelPackage,
        [hubert_onnx, rmvpe_onnx]: [&Path; 2],
        output_dir: impl AsRef<Path>,
        profile: RvcTrtProfile,
        cache_directory: Option<&Path>,
        mut progress: impl FnMut(PlanBuildProgress) -> Result<(), NativeBuildError>,
    ) -> Result<Self, NativeBuildError> {
        profile.validate()?;
        let model_config = package
            .validate_rvc_synth()
            .map_err(|e| NativeBuildError::Argument(e.to_string()))?;
        let rvc_version = vocal_model::RvcVersion::from_feature_width(model_config.feature_width)
            .map_err(|e| NativeBuildError::Argument(e.to_string()))?;
        builder_options.rvc_version = rvc_version;
        fs::create_dir_all(output_dir.as_ref())?;
        let external_stft = builder_options.rmvpe_fft_cufft;
        let is_vfrm = |path: &Path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    extension.eq_ignore_ascii_case("vfr") || extension.eq_ignore_ascii_case("vfrm")
                })
        };
        let mut completed = 0;
        let synth_signature = cache_directory
            .map(|_| crate::plan_cache::synth_signature(package))
            .transpose()?;
        // Hold only RMVPE across its two builds. The weak model cache alone
        // would drop it after realtime, then decode all weights again for full.
        let mut rmvpe_package = None;
        let mut compile = |name: &str,
                           mut options: NativeBuildOptions|
         -> Result<PathBuf, NativeBuildError> {
            let label = match options.output.file_stem().and_then(|value| value.to_str()) {
                Some("hubert") => "HuBERT",
                Some("rmvpe-realtime") => "RMVPE realtime",
                Some("rmvpe-full") => "RMVPE full window",
                Some("frontend") => "Feature frontend",
                _ => "RVC Synth",
            };
            progress(PlanBuildProgress {
                name: label,
                completed,
                total: 5,
                finished: false,
                cache_hit: false,
                elapsed_ms: 0.,
            })?;
            let started = Instant::now();
            let source = match name {
                "hubert" => Some(hubert_onnx),
                "rmvpe" => Some(rmvpe_onnx),
                _ => None,
            };
            let entry = cache_directory
                .map(|root| {
                    let source_signature = source
                        .map(|source| crate::plan_cache::source_signature(root, source))
                        .transpose()?;
                    let key = crate::plan_cache::key(
                        name,
                        &options,
                        source_signature,
                        if name == "synth" {
                            synth_signature
                        } else {
                            None
                        },
                    )?;
                    Ok::<_, NativeBuildError>(crate::plan_cache::Entry::new(root, name, key))
                })
                .transpose()?;
            let cache_hit = entry.as_ref().is_some_and(|entry| entry.valid());
            if let Some(entry) = &entry {
                options.output = entry.path.clone();
            }
            let builder = NativeTensorRtBuilder::new(options);
            let result = if cache_hit {
                Ok(entry.as_ref().unwrap().path.clone())
            } else {
                match name {
                    "hubert" if is_vfrm(hubert_onnx) => {
                        let package = vocal_model::load_cache_shared(hubert_onnx)
                            .map_err(|e| NativeBuildError::Api(e.to_string()))?;
                        builder.compile_hubert_vfrm(&package)
                    }
                    "hubert" => builder
                        .compile_onnx_file_with_profile(hubert_onnx, OnnxProfileKind::Samples),
                    "rmvpe" if is_vfrm(rmvpe_onnx) => {
                        if rmvpe_package.is_none() {
                            rmvpe_package = Some(
                                vocal_model::load_cache_shared(rmvpe_onnx)
                                    .map_err(|e| NativeBuildError::Api(e.to_string()))?,
                            );
                        }
                        builder.compile_rmvpe_vfrm(rmvpe_package.as_ref().unwrap())
                    }
                    "rmvpe" => {
                        if external_stft {
                            return Err(NativeBuildError::Argument(
                                "cuFFT RMVPE frontend requires an RMVPE VFRM package".into(),
                            ));
                        }
                        builder.compile_onnx_file_with_profile(rmvpe_onnx, OnnxProfileKind::Samples)
                    }
                    "frontend" => builder.compile_frontend(),
                    "synth" => builder.compile_vfrm(package),
                    _ => Err(NativeBuildError::Argument(
                        "unknown RVC TensorRT graph".into(),
                    )),
                }
            };
            let stage = match name {
                "hubert" => "build.hubert",
                "rmvpe" => "build.rmvpe",
                "frontend" => "build.frontend",
                "synth" => "build.synth",
                _ => "build.unknown",
            };
            let path = result.map_err(|error| error.with_stage(stage))?;
            if !cache_hit && let Some(entry) = &entry {
                entry.seal()?;
            }
            if label == "RMVPE full window" {
                rmvpe_package = None;
            }
            completed += 1;
            progress(PlanBuildProgress {
                name: label,
                completed,
                total: 5,
                finished: true,
                cache_hit,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.,
            })?;
            Ok(path)
        };
        let precision = builder_options.precision;
        let hubert_precision = builder_options.hubert_precision;
        let hubert_feature_precision = builder_options.hubert_feature_precision;
        let rmvpe_fft_mode = if builder_options.rmvpe_fft_radix2 {
            1
        } else if builder_options.rmvpe_fft_cufft {
            2
        } else {
            0
        };
        if builder_options.rmvpe_fft_radix2 && builder_options.rmvpe_fft_cufft {
            return Err(NativeBuildError::Argument(
                "RMVPE FFT mode cannot select both radix2 and cuFFT".into(),
            ));
        }
        let rmvpe_debug_outputs = builder_options.rmvpe_debug_outputs;
        let rmvpe_precision = builder_options.rmvpe_precision;
        let rmvpe_encoder_precision = builder_options.rmvpe_encoder_precision;
        let rmvpe_decoder_precision = builder_options.rmvpe_decoder_precision;
        let rmvpe_stft_precision = builder_options.rmvpe_stft_precision;
        let rmvpe_gru_precision = builder_options.rmvpe_gru_precision;
        let rmvpe_logits_precision = builder_options.rmvpe_logits_precision;
        let synth_precision = builder_options.synth_precision;
        let synth_resblock_precision = builder_options.synth_resblock_precision;
        let synth_resblock_stage_mask = builder_options.synth_resblock_stage_mask;
        let synth_resblock_conv1_precision = builder_options.synth_resblock_conv1_precision;
        let synth_resblock_conv1_stage_mask = builder_options.synth_resblock_conv1_stage_mask;
        let synth_resblock_conv2_precision = builder_options.synth_resblock_conv2_precision;
        let synth_resblock_conv2_stage_mask = builder_options.synth_resblock_conv2_stage_mask;
        let synth_w8a16_conv2_mask = builder_options.synth_w8a16_conv2_mask;
        let synth_w8a8_conv1_mask = builder_options.synth_w8a8_conv1_mask;
        let synth_w8a8_conv2_mask = builder_options.synth_w8a8_conv2_mask;
        let synth_w8a8_activation_scale = builder_options.synth_w8a8_activation_scale;
        let synth_fuse_resblock_scale = builder_options.synth_fuse_resblock_scale;
        let synth_polyphase_upsample = builder_options.synth_polyphase_upsample;
        let synth_full_fp16 = builder_options.synth_full_fp16;
        let synth_fp16_input_scale = builder_options.synth_fp16_input_scale;
        let synth_fp16_residual_accum = builder_options.synth_fp16_residual_accum;
        let synth_fp16_source = builder_options.synth_fp16_source;
        let synth_fp16_noise = builder_options.synth_fp16_noise;
        let synth_fp16_noise_stage_mask = builder_options.synth_fp16_noise_stage_mask;
        let synth_fp16_coherent_stage_mask = builder_options.synth_fp16_coherent_stage_mask;
        let synth_fp16_fp32_stage_mask = builder_options.synth_fp16_fp32_stage_mask;
        let synth_fp16_post = builder_options.synth_fp16_post;
        // Exact offline windows can coincide with realtime presets. They must
        // still decode the complete sequence instead of the realtime tail.
        let dispatch_tune = if profile.offline {
            DispatchTune::Auto
        } else if builder_options.dispatch_tune == DispatchTune::Auto {
            if profile.min_samples == 11_200 && profile.max_samples == 11_200 {
                DispatchTune::Realtime11200
            } else if profile.min_samples == 44_960 && profile.max_samples == 44_960 {
                DispatchTune::Realtime44960
            } else {
                DispatchTune::Auto
            }
        } else {
            builder_options.dispatch_tune
        };
        let weight_int8 = builder_options.quantize_weights;
        let fused_qkv = builder_options.fused_qkv;
        let fused_rvc_qkv = builder_options.fused_rvc_qkv;
        let mut options = builder_options.clone();
        options.output = output_dir.as_ref().join("hubert.plan");
        options.min_samples = profile.min_samples;
        options.opt_samples = profile.opt_samples;
        options.max_samples = profile.max_samples;
        options.precision = hubert_precision;
        options.hubert_feature_precision = hubert_feature_precision;
        options.dispatch_tune = dispatch_tune;
        let hubert_plan = compile("hubert", options)?;
        // RMVPE has two application shapes. Build each as a fixed profile so
        // TensorRT can select one tactic set and its native CUDA graph without
        // paying a dynamic-shape transition on every callback.
        let mut options = builder_options.clone();
        options.output = output_dir.as_ref().join("rmvpe-realtime.plan");
        options.min_samples = RMVPE_REALTIME_SAMPLES as i32;
        options.opt_samples = RMVPE_REALTIME_SAMPLES as i32;
        options.max_samples = RMVPE_REALTIME_SAMPLES as i32;
        options.precision = rmvpe_precision;
        options.dispatch_tune = dispatch_tune;
        let rmvpe_realtime_plan = compile("rmvpe", options)?;
        let mut options = builder_options.clone();
        options.output = output_dir.as_ref().join("rmvpe-full.plan");
        // Exact application presets use one fixed full shape. The legacy
        // `reference` profile still spans three windows, so retain its broad
        // range for compatibility while the 4960 realtime plan stays fixed.
        options.min_samples = if profile.min_samples == profile.max_samples {
            profile.max_samples
        } else {
            profile.min_samples
        };
        options.opt_samples = if profile.min_samples == profile.max_samples {
            profile.max_samples
        } else {
            profile.opt_samples
        };
        options.max_samples = profile.max_samples;
        options.precision = rmvpe_precision;
        options.dispatch_tune = dispatch_tune;
        let rmvpe_full_plan = compile("rmvpe", options)?;
        let rmvpe_plan = rmvpe_full_plan.clone();
        let mut options = builder_options.clone();
        options.output = output_dir.as_ref().join("frontend.plan");
        options.min_frames = profile.min_hubert_frames.min(profile.min_pitch_frames);
        options.opt_frames = profile.opt_hubert_frames.max(profile.opt_pitch_frames);
        options.max_frames = profile
            .max_hubert_frames
            .max(profile.max_pitch_frames)
            .max(profile.max_rvc_frames);
        options.precision = PrecisionMode::Fp32;
        options.dispatch_tune = dispatch_tune;
        let frontend_plan = compile("frontend", options)?;
        let mut options = builder_options.clone();
        options.output = output_dir.as_ref().join("synth.plan");
        options.min_frames = if profile.min_synth_frames > 0 {
            profile.min_synth_frames
        } else {
            profile.min_rvc_frames
        };
        options.opt_frames = if profile.opt_synth_frames > 0 {
            profile.opt_synth_frames
        } else {
            profile.opt_rvc_frames
        };
        options.max_frames = if profile.max_synth_frames > 0 {
            profile.max_synth_frames
        } else {
            profile.max_rvc_frames
        };
        // Keep the acoustic encoder/flow precision independent from the
        // decoder. The native ABI carries `synth_precision` separately, so a
        // Synth FP16 plan must not silently lower the RVC front half.
        options.precision = precision;
        options.dispatch_tune = dispatch_tune;
        let static_skip_head = if !profile.offline && profile.min_samples == profile.max_samples {
            let (skip_head, return_frames) = realtime_crop_for_profile(
                &profile,
                profile.max_samples as usize,
                profile.max_rvc_frames as usize,
            );
            if skip_head > 0
                && return_frames > 0
                && (profile.realtime.is_some()
                    || matches!(
                        dispatch_tune,
                        DispatchTune::Realtime11200 | DispatchTune::Realtime44960
                    ))
            {
                skip_head as i32
            } else {
                0
            }
        } else {
            0
        };
        options.synth_skip_head = static_skip_head;
        let synth_tail_mode = static_skip_head > 0;
        if !synth_tail_mode {
            // Never trigger legacy C++ dispatch_tune static crop when Rust
            // resolved zero skip_head (e.g. a custom 11200/44960 profile with
            // extra_samples_16k == 0 or an offline window).
            options.dispatch_tune = DispatchTune::Auto;
        }
        let synth_plan = compile("synth", options)?;
        Ok(Self {
            hubert_plan,
            rvc_version,
            rmvpe_plan,
            rmvpe_realtime_plan: Some(rmvpe_realtime_plan),
            rmvpe_full_plan: Some(rmvpe_full_plan),
            frontend_plan,
            synth_plan,
            profile,
            synth_tail_mode,
            precision,
            hubert_precision,
            hubert_feature_precision,
            rmvpe_fft_mode,
            rmvpe_external_stft: external_stft,
            rmvpe_debug_outputs,
            rmvpe_precision,
            rmvpe_encoder_precision,
            rmvpe_decoder_precision,
            rmvpe_stft_precision,
            rmvpe_gru_precision,
            rmvpe_logits_precision,
            synth_precision,
            synth_resblock_precision,
            synth_resblock_stage_mask,
            synth_resblock_conv1_precision,
            synth_resblock_conv1_stage_mask,
            synth_resblock_conv2_precision,
            synth_resblock_conv2_stage_mask,
            synth_w8a16_conv2_mask,
            synth_w8a8_conv1_mask,
            synth_w8a8_conv2_mask,
            synth_w8a8_activation_scale,
            synth_fuse_resblock_scale,
            synth_polyphase_upsample,
            synth_full_fp16,
            synth_fp16_input_scale,
            synth_fp16_residual_accum,
            synth_fp16_source,
            synth_fp16_noise,
            synth_fp16_noise_stage_mask,
            synth_fp16_coherent_stage_mask,
            synth_fp16_fp32_stage_mask,
            synth_fp16_post,
            dispatch_tune,
            tactic_sources: builder_options.tactic_sources,
            weight_int8,
            fused_qkv,
            fused_rvc_qkv,
        })
    }
}
