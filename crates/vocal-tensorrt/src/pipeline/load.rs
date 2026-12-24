use super::{
    AcousticInputBuffers, ActiveFrames, BindingShapes, CudaBuffer, CudaEvent, CudaStream,
    CufftFrontend, DevicePitchMatcher, DiagnosticsConfig, GpuRetrievalIndex, GraphCacheState,
    GraphReplayMode, NativeBuildError, OwnedContext, PipelineRuntimeConfig, RMVPE_REALTIME_SAMPLES,
    RVC_F0_CACHE_FRAMES, RetrievalProtection, RetrievalState, RmvpeDebugBuffers, RollingF0State,
    RvcSynthConfig, RvcTrtPipeline, RvcTrtPipelineArtifacts, SYNTH_RANDOM_SEED, StageBuffers,
    StageContexts, StageEvents, StageStreams, SynthState,
};
use crate::{PinnedHostRing, config::TensorRtConfig};
use crate::{Runtime, cufft::unique_shapes};
use vocal_model::RetrievalIndex;

impl RvcTrtPipeline {
    /// Load using the complete semantic configuration. This is the preferred
    /// embedding API because build, runtime, and diagnostics choices stay
    /// together at the call site.
    pub fn load_with_config(
        artifacts: &RvcTrtPipelineArtifacts,
        model_config: RvcSynthConfig,
        config: &TensorRtConfig,
    ) -> Result<Self, NativeBuildError> {
        Self::load_with_runtime_config(
            artifacts,
            model_config,
            config.runtime.clone(),
            config.diagnostics.clone(),
        )
    }

    /// Compatibility environment adapter for applications that have not yet
    /// migrated to [`TensorRtConfig`].
    pub fn load_from_env(
        artifacts: &RvcTrtPipelineArtifacts,
        model_config: RvcSynthConfig,
    ) -> Result<Self, NativeBuildError> {
        let config = TensorRtConfig::from_env()?;
        Self::load_with_config(artifacts, model_config, &config)
    }

    pub fn load(
        artifacts: &RvcTrtPipelineArtifacts,
        config: RvcSynthConfig,
    ) -> Result<Self, NativeBuildError> {
        Self::load_with_runtime_config(
            artifacts,
            config,
            PipelineRuntimeConfig::default(),
            DiagnosticsConfig::default(),
        )
    }

    /// Load a pipeline with typed runtime and diagnostic policy. Build-time
    /// options remain recorded in the artifact manifest; these values control
    /// only execution and host-side observability.
    pub fn load_with_runtime_config(
        artifacts: &RvcTrtPipelineArtifacts,
        config: RvcSynthConfig,
        runtime_config: PipelineRuntimeConfig,
        diagnostics: DiagnosticsConfig,
    ) -> Result<Self, NativeBuildError> {
        Self::load_with_runtime_config_and_retrieval(
            artifacts,
            config,
            runtime_config,
            diagnostics,
            None,
        )
    }

    /// Load a pipeline and optionally transfer a parsed RVC FAISS index to
    /// device memory. The CPU parser remains owned by the caller; only the
    /// normalized arrays are copied into the GPU resident retrieval handle.
    pub fn load_with_runtime_config_and_retrieval(
        artifacts: &RvcTrtPipelineArtifacts,
        config: RvcSynthConfig,
        runtime_config: PipelineRuntimeConfig,
        diagnostics: DiagnosticsConfig,
        retrieval: Option<&RetrievalIndex>,
    ) -> Result<Self, NativeBuildError> {
        artifacts.profile.validate()?;
        if runtime_config.graph_cache_size == 0 || runtime_config.graph_cache_size > 64 {
            return Err(NativeBuildError::Argument(
                "graph cache size must be in 1..=64".into(),
            ));
        }
        if config.feature_width != artifacts.rvc_version.feature_width() as u64 {
            return Err(NativeBuildError::Argument(
                "TensorRT artifact RVC version disagrees with Synth feature width; rebuild plans for this model".into(),
            ));
        }
        let hubert_runtime = Runtime::shared(&artifacts.hubert_plan)
            .map_err(|error| error.with_stage("load.hubert"))?;
        let rmvpe_realtime_path = artifacts
            .rmvpe_realtime_plan
            .as_ref()
            .unwrap_or(&artifacts.rmvpe_plan);
        let rmvpe_full_path = artifacts
            .rmvpe_full_plan
            .as_ref()
            .unwrap_or(&artifacts.rmvpe_plan);
        let rmvpe_realtime_runtime = Runtime::shared(rmvpe_realtime_path)
            .map_err(|error| error.with_stage("load.rmvpe_realtime"))?;
        let rmvpe_full_runtime = Runtime::shared(rmvpe_full_path)
            .map_err(|error| error.with_stage("load.rmvpe_full"))?;
        let frontend_runtime = Runtime::shared(&artifacts.frontend_plan)
            .map_err(|error| error.with_stage("load.frontend"))?;
        let synth_runtime = Runtime::shared(&artifacts.synth_plan)
            .map_err(|error| error.with_stage("load.synth"))?;
        let p = &artifacts.profile;
        let graph_mode = runtime_config.resolved_graph_mode();
        // TensorRT-RTX's whole-graph strategy performs capture after JIT
        // specialization and owns replay inside enqueueV3. It must be chosen
        // while creating each execution context; changing it after the first
        // enqueue is not supported by the SDK.
        let native_cuda_graphs = graph_mode == GraphReplayMode::NativeSubgraphs;
        let parallel_acoustic = native_cuda_graphs && runtime_config.parallel_acoustic;
        let hubert_bytes = hubert_runtime.workspace_size()?;
        let sequential = [
            rmvpe_realtime_runtime.workspace_size()?,
            rmvpe_full_runtime.workspace_size()?,
            frontend_runtime.workspace_size()?,
            synth_runtime.workspace_size()?,
        ];
        let bytes = sequential
            .into_iter()
            .max()
            .unwrap()
            .max(if parallel_acoustic { 0 } else { hubert_bytes });
        let workspace = CudaBuffer::new(bytes.max(1))?;
        let parallel_hubert = parallel_acoustic
            .then(|| CudaBuffer::new(hubert_bytes.max(1)))
            .transpose()?;
        tracing::info!(
            activation_bytes = bytes + if parallel_acoustic { hubert_bytes } else { 0 },
            independent_bytes = sequential.iter().sum::<usize>() + hubert_bytes,
            "allocated TensorRT activation storage"
        );
        // SAFETY: the two RMVPE contexts are mutually exclusive. Decode on
        // the main stream waits for both acoustic stages. Only HuBERT may
        // overlap RMVPE, in which case it receives a separate allocation.
        // Locals and StageContexts both drop contexts before the buffers.
        let create = |runtime, storage| unsafe {
            OwnedContext::with_workspace(runtime, native_cuda_graphs, Some(storage))
        };
        let mut hubert = create(
            hubert_runtime,
            parallel_hubert.as_ref().unwrap_or(&workspace),
        )?;
        let mut rmvpe_realtime = create(rmvpe_realtime_runtime, &workspace)?;
        let mut rmvpe_full = create(rmvpe_full_runtime, &workspace)?;
        let mut frontend = create(frontend_runtime, &workspace)?;
        let mut synth = create(synth_runtime, &workspace)?;
        let feature_width = config.feature_width as usize;
        for (name, shape) in [
            ("HuBERT features", hubert.tensor_shape("features")?),
            ("frontend input", frontend.tensor_shape("hubert_features")?),
            ("Synth feats", synth.tensor_shape("feats")?),
        ] {
            if shape.len() != 3 || shape[2] != feature_width as i64 {
                return Err(NativeBuildError::Argument(format!(
                    "{name} has shape {shape:?}, expected [1,frames,{feature_width}] for {}",
                    artifacts.rvc_version.as_str()
                )));
            }
        }
        if retrieval.is_some_and(|index| index.dimensions() != feature_width) {
            return Err(NativeBuildError::Argument(
                "retrieval index dimensions disagree with RVC model version".into(),
            ));
        }
        let synth_tail_controls = synth.has_tensor("return_length")?;
        let stream = CudaStream::new()?;
        let acoustic_hubert_stream = CudaStream::new()?;
        let acoustic_rmvpe_stream = CudaStream::new()?;
        let rmvpe_external_stft = artifacts.rmvpe_external_stft;
        let graph_cache_capacity = runtime_config.graph_cache_size.max(1);
        let mut cufft_frontends = Vec::new();
        if rmvpe_external_stft {
            let shapes = unique_shapes([
                RMVPE_REALTIME_SAMPLES,
                p.min_samples as usize,
                p.opt_samples as usize,
                p.max_samples as usize,
            ]);
            for samples in shapes {
                let cufft_stream = if parallel_acoustic {
                    &acoustic_rmvpe_stream
                } else {
                    &stream
                };
                cufft_frontends.push((samples, CufftFrontend::new(samples, cufft_stream)?));
            }
        }
        // `isStreamCapturable` is queried lazily in `process_inner` because
        // dynamic TensorRT shapes are not concrete at context creation.
        let stage_events = StageEvents {
            waveform_ready: CudaEvent::new_no_timing()?,
            hubert_start: CudaEvent::new()?,
            hubert_end: CudaEvent::new()?,
            retrieval_start: CudaEvent::new()?,
            retrieval_end: CudaEvent::new()?,
            rmvpe_start: CudaEvent::new()?,
            rmvpe_end: CudaEvent::new()?,
            frontend_start: CudaEvent::new()?,
            frontend_end: CudaEvent::new()?,
            synth_start: CudaEvent::new()?,
            synth_end: CudaEvent::new()?,
        };
        let latent = config.latent_channels as usize;
        let up = config
            .upsample_rates
            .iter()
            .try_fold(1usize, |v, r| v.checked_mul(*r as usize))
            .ok_or_else(|| NativeBuildError::Argument("upsample product overflow".into()))?;
        let alloc = |bytes: usize| CudaBuffer::new(bytes.max(4));
        // These capacities cover the largest shipped realtime profile. The
        // RMVPE U-Net reflects mel time to a multiple of 32 (44960 -> 288),
        // so its debug bottleneck/GRU/logit outputs use the padded length even
        // though public pitch is cropped to 282 frames. Buffers are allocated
        // once so parity diagnostics never introduce an undersized output
        // binding or a per-call device allocation.
        // Older pipeline manifests did not persist the debug-output flag.
        // Infer it from the loaded execution context so such plans still
        // receive an address for every declared output. New manifests keep
        // the explicit flag, while production plans without these tensors
        // simply return an API error from the probe and remain unchanged.
        let plan_has_rmvpe_debug_outputs = rmvpe_full.has_tensor("rmvpe_debug_mel")?
            || rmvpe_realtime.has_tensor("rmvpe_debug_mel")?;
        let rmvpe_debug_outputs = artifacts.rmvpe_debug_outputs || plan_has_rmvpe_debug_outputs;
        let debug_intermediates = diagnostics.debug_intermediates;
        let retrieval = retrieval.map(GpuRetrievalIndex::new).transpose()?;
        let retrieval_protection = if retrieval.is_some() && config.uses_f0 {
            Some(RetrievalProtection::new(
                p.max_hubert_frames as usize,
                feature_width,
                &stream,
            )?)
        } else {
            None
        };
        let rmvpe_max_padded_frames = (p.max_pitch_frames as usize).div_ceil(32) * 32;
        let pitch_cache = alloc(RVC_F0_CACHE_FRAMES * 4)?;
        let pitch_cache_scratch = alloc(RVC_F0_CACHE_FRAMES * 4)?;
        pitch_cache.zero_async(&stream)?;
        pitch_cache_scratch.zero_async(&stream)?;
        let debug_buffers = if rmvpe_debug_outputs {
            Some(RmvpeDebugBuffers {
                mel: alloc(p.max_pitch_frames as usize * 128 * 4)?,
                bottleneck: alloc(512 * (rmvpe_max_padded_frames / 32) * 4 * 4)?,
                unet: alloc(rmvpe_max_padded_frames * 16 * 128 * 4)?,
                gru: alloc(rmvpe_max_padded_frames * 512 * 4)?,
                logits: alloc(rmvpe_max_padded_frames * 360 * 4)?,
            })
        } else {
            None
        };
        let rnd_bytes = (latent * p.max_rvc_frames as usize * 4).max(4);
        let noise_bytes = (p.max_rvc_frames as usize * up * 4).max(4);
        let noise_host_ring = if config.uses_f0 {
            Some(PinnedHostRing::new(2, noise_bytes)?)
        } else {
            None
        };
        let pitch_matcher =
            DevicePitchMatcher::new(p.max_pitch_frames.max(p.max_rvc_frames) as usize, &stream)?;
        let mut pipeline = Self {
            config,
            profile: p.clone(),
            audio_workspace: Vec::new(),
            contexts: StageContexts {
                _workspace: workspace,
                _parallel_hubert: parallel_hubert,
                hubert,
                rmvpe_realtime,
                rmvpe_full,
                frontend,
                synth,
            },
            streams: StageStreams {
                main: stream,
                hubert: acoustic_hubert_stream,
                rmvpe: acoustic_rmvpe_stream,
                parallel_acoustic,
            },
            runtime_config,
            diagnostics,
            rmvpe_external_stft,
            cufft_frontends,
            stage_events,
            input: AcousticInputBuffers {
                waveform: alloc(p.max_samples as usize * 4)?,
                waveform_host_ring: PinnedHostRing::new(3, p.max_samples as usize * 4)?,
                // One inference can upload threshold, ratio, p_len, return_length and sid.
                // None of those pinned slots may be reused before stream completion.
                control_host_ring: PinnedHostRing::new(6, std::mem::size_of::<i32>())?,
                audio_host_ring: PinnedHostRing::new(3, p.max_rvc_frames as usize * up * 4)?,
                threshold: alloc(4)?,
                hubert_features: alloc(p.max_hubert_frames as usize * feature_width * 4)?,
            },
            retrieval: RetrievalState {
                index: retrieval,
                protection: retrieval_protection,
                ratio: alloc(4)?,
                last_ratio: 0.0,
                pending_ratio: None,
                protect: 0.33,
            },
            active: ActiveFrames {
                hubert: 0,
                rvc: 0,
                pitch: 0,
                waveform_samples: 0,
                streaming_pitch: false,
            },
            pitch_matcher,
            bindings: StageBuffers {
                pitchf_raw: alloc(p.max_pitch_frames as usize * 4)?,
                rmvpe_magnitude: if rmvpe_external_stft {
                    Some(alloc(p.max_pitch_frames as usize * 513 * 4)?)
                } else {
                    None
                },
                p_len: alloc(4)?,
                sid: alloc(4)?,
                feats: alloc(p.max_rvc_frames as usize * feature_width * 4)?,
                pitch: alloc(p.max_rvc_frames as usize * 4)?,
                pitchf: alloc(p.max_rvc_frames as usize * 4)?,
            },
            debug_buffers,
            rolling_f0: RollingF0State {
                cache: pitch_cache,
                scratch: pitch_cache_scratch,
                initialized: false,
            },
            synthesis: SynthState {
                rnd: alloc(rnd_bytes)?,
                nsf_noise: alloc(noise_bytes)?,
                audio: alloc(p.max_rvc_frames as usize * up * 4)?,
                synth_return_length: alloc(4)?,
                synth_tail_controls,
                synth_tail_mode: artifacts.synth_tail_mode,
                rnd_host_ring: PinnedHostRing::new(2, rnd_bytes)?,
                noise_host_ring,
                last_rnd_slot: 0,
                last_rnd_len: 0,
                last_noise_slot: 0,
                last_noise_len: 0,
                random_state: SYNTH_RANDOM_SEED,
                last_sid: None,
                last_p_len: None,
                last_synth_return_length: None,
            },
            debug_intermediates,
            rmvpe_debug_outputs,
            shapes: BindingShapes {
                hubert_frame_shape: None,
                pitch_frame_shape: None,
                key: None,
            },
            graphs: GraphCacheState::new(graph_mode, graph_cache_capacity),
        };
        pipeline.input.control_host_ring.upload_f32(
            &pipeline.input.threshold,
            &[0.03_f32],
            &pipeline.streams.main,
        )?;
        pipeline.input.control_host_ring.upload_f32(
            &pipeline.retrieval.ratio,
            &[0.0_f32],
            &pipeline.streams.main,
        )?;
        Ok(pipeline)
    }
}
