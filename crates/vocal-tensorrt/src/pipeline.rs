//! End-to-end CUDA pipeline for the waveform HuBERT/RMVPE exports and the
//! source-independent VFRM Synth graph.
//!
//! The four engines execute on one stream.  Activations stay device resident;
//! only the waveform upload and final audio download cross the host boundary.

mod artifacts;
mod profile;
mod stages;

pub use artifacts::{PlanBuildProgress, RvcTrtPipelineArtifacts};
pub use profile::{RvcRealtimeConfig, RvcTrtProfile};

use profile::{RVC_HOP_SAMPLES, hubert_frames_for_samples, realtime_crop_for_samples};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vocal_model::{RetrievalIndex, RvcSynthConfig};

use crate::timing::CudaEvent;
use crate::{
    CudaBuffer, CudaGraphExec, CudaStream, GpuRetrievalIndex, OwnedContext, PinnedHostRing,
    Runtime,
    config::{DiagnosticsConfig, GraphReplayMode, PipelineRuntimeConfig, TensorRtConfig},
    cufft::{CufftFrontend, unique_shapes},
    error::NativeBuildError,
    pitch_matching::DevicePitchMatcher,
    retrieval::protection::RetrievalProtection,
};

/// Realtime RMVPE window used by RVC WebUI/Applio. Their `block+800` input is
/// rounded to the 5120-sample extractor window and trimmed by one hop.
pub const RMVPE_REALTIME_SAMPLES: usize = 4_960;
pub const RVC_F0_CACHE_FRAMES: usize = 1_024;
const RVC_F0_LEFT_TRIM: usize = 3;
const RVC_F0_RIGHT_TRIM: usize = 1;
const SYNTH_RANDOM_SEED: u64 = 0x4d595df4d0f33173;

#[derive(Debug, Clone, Copy)]
pub struct RvcTrtTimings {
    pub upload_ms: f64,
    pub hubert_enqueue_ms: f64,
    pub retrieval_enqueue_ms: f64,
    pub rmvpe_enqueue_ms: f64,
    pub frontend_enqueue_ms: f64,
    pub synth_enqueue_ms: f64,
    pub total_ms: f64,
}

pub struct RvcTrtOutput {
    pub audio: Vec<f32>,
    /// Optional debug snapshot AFTER retrieval blending (when enabled).
    /// Copied after synchronization; use index_ratio=0 to inspect raw HuBERT.
    pub hubert_features: Option<Vec<f32>>,
    /// Features after the native HuBERT append/interpolation/crop frontend.
    /// This is populated only in debug mode so parity tools can compare the
    /// exact Synth input rather than reconstructing it on the host.
    pub rvc_features: Option<Vec<f32>>,
    pub pitchf: Option<Vec<f32>>,
    /// F0 after the native frontend crop, also only for parity diagnostics.
    pub aligned_pitchf: Option<Vec<f32>>,
    pub pitch: Option<Vec<i32>>,
    /// Exact stochastic Synth inputs for reproducible reference inference.
    /// Host-side snapshots are absent outside parity diagnostics.
    pub synth_random: Option<Vec<f32>>,
    pub synth_noise: Option<Vec<f32>>,
    pub valid_synth_frames: usize,
    pub synth_skip_head: usize,
    pub synth_output_frames: usize,
    /// RMVPE diagnostic tensors emitted by a debug build. These remain on
    /// device in the production graph and are absent unless the plan was
    /// compiled with `VOCAL_TRT_RMVPE_DEBUG_OUTPUTS=1`.
    pub rmvpe_mel: Option<Vec<f32>>,
    pub rmvpe_bottleneck: Option<Vec<f32>>,
    pub rmvpe_unet: Option<Vec<f32>>,
    pub rmvpe_gru: Option<Vec<f32>>,
    pub rmvpe_logits: Option<Vec<f32>>,
    pub hubert_frames: usize,
    pub pitch_frames: usize,
    pub rvc_frames: usize,
    /// Number of frames consumed by the Synth graph. Realtime mode keeps the
    /// complete `rvc_frames` context and the engine crops the waveform after
    /// the reference `skip_head`; offline mode has the same value.
    pub synth_frames: usize,
    pub timings: RvcTrtTimings,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PipelineShapeKey {
    samples: usize,
    rmvpe_samples: usize,
    hubert_frames: usize,
    pitch_frames: usize,
    frontend_pitch_frames: usize,
    rvc_frames: usize,
    synth_frames: usize,
    synth_skip_head: usize,
    synth_return_frames: usize,
    f0_advance_frames: usize,
    streaming_f0: bool,
}

struct StageEvents {
    hubert_start: CudaEvent,
    hubert_end: CudaEvent,
    retrieval_start: CudaEvent,
    retrieval_end: CudaEvent,
    rmvpe_start: CudaEvent,
    rmvpe_end: CudaEvent,
    frontend_start: CudaEvent,
    frontend_end: CudaEvent,
    synth_start: CudaEvent,
    synth_end: CudaEvent,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RvcCudaGraphStats {
    #[serde(default)]
    pub mode: GraphReplayMode,
    pub enabled: bool,
    /// Opt-in two-stream HuBERT/RMVPE execution. It is reported so benchmark
    /// JSON cannot be mistaken for the serial graph path.
    #[serde(default)]
    pub parallel_acoustic: bool,
    /// TensorRT-RTX owns capture/replay through IRuntimeConfig. This is the
    /// preferred path on RTX 1.6 and does not increment the application-level
    /// capture/replay counters below.
    #[serde(default)]
    pub native_strategy: bool,
    /// Whether the Rust/CUDA wrapper is using an externally instantiated graph
    /// (the fallback for engines that opt out of TensorRT's native strategy).
    #[serde(default)]
    pub external_strategy: bool,
    /// Shape-specialization transitions observed by the Rust manager while
    /// TensorRT performs its own capture/replay. These are lifecycle counters
    /// (the SDK does not expose its internal graph cache counters).
    #[serde(default)]
    pub native_captures: u64,
    #[serde(default)]
    pub native_replays: u64,
    #[serde(default)]
    pub native_invalidations: u64,
    pub captures: u64,
    pub replays: u64,
    pub invalidations: u64,
    /// Number of executable whole-pipeline graphs currently retained.
    #[serde(default)]
    pub graph_cache_entries: usize,
    /// Configured upper bound for the application-level graph cache.
    #[serde(default)]
    pub graph_cache_capacity: usize,
    /// Cache lookup counters for the application-level graph path.
    #[serde(default)]
    pub graph_cache_hits: u64,
    #[serde(default)]
    pub graph_cache_misses: u64,
    #[serde(default)]
    pub graph_evictions: u64,
}

/// A captured whole-pipeline graph is tied to the dynamic shape key and the
/// fixed device buffer addresses installed during capture. Keeping the key
/// beside the executable lets the fallback path retain both the 11200 and
/// 44960 realtime graphs instead of throwing one away on every transition.
struct ExternalGraphEntry {
    key: PipelineShapeKey,
    exec: CudaGraphExec,
    last_used: u64,
}

struct HybridGraphEntry {
    key: PipelineShapeKey,
    acoustic: Option<CudaGraphExec>,
    decode: Option<CudaGraphExec>,
    last_used: u64,
}

pub struct RvcTrtPipeline {
    pub config: RvcSynthConfig,
    pub profile: RvcTrtProfile,
    hubert: OwnedContext,
    rmvpe_realtime: OwnedContext,
    rmvpe_full: OwnedContext,
    frontend: OwnedContext,
    synth: OwnedContext,
    stream: CudaStream,
    acoustic_hubert_stream: CudaStream,
    acoustic_rmvpe_stream: CudaStream,
    parallel_acoustic: bool,
    runtime_config: PipelineRuntimeConfig,
    diagnostics: DiagnosticsConfig,
    rmvpe_external_stft: bool,
    cufft_frontends: Vec<(usize, CufftFrontend)>,
    stage_events: StageEvents,
    waveform: CudaBuffer,
    waveform_host_ring: PinnedHostRing,
    control_host_ring: PinnedHostRing,
    audio_host_ring: PinnedHostRing,
    threshold: CudaBuffer,
    hubert_features: CudaBuffer,
    retrieval: Option<GpuRetrievalIndex>,
    retrieval_protection: Option<RetrievalProtection>,
    retrieval_ratio: CudaBuffer,
    last_retrieval_ratio: f32,
    pending_retrieval_ratio: Option<f32>,
    protect_value: f32,
    active_hubert_frames: usize,
    active_rvc_frames: usize,
    active_pitch_frames: usize,
    active_streaming_pitch: bool,
    pitch_matcher: DevicePitchMatcher,
    pitchf_raw: CudaBuffer,
    rmvpe_magnitude: CudaBuffer,
    p_len: CudaBuffer,
    sid: CudaBuffer,
    feats: CudaBuffer,
    pitch: CudaBuffer,
    pitchf: CudaBuffer,
    rmvpe_debug_mel: CudaBuffer,
    rmvpe_debug_bottleneck: CudaBuffer,
    rmvpe_debug_unet: CudaBuffer,
    rmvpe_debug_gru: CudaBuffer,
    rmvpe_debug_logits: CudaBuffer,
    pitch_cache: CudaBuffer,
    pitch_cache_scratch: CudaBuffer,
    pitch_cache_initialized: bool,
    rnd: CudaBuffer,
    nsf_noise: CudaBuffer,
    audio: CudaBuffer,
    // A few development artifacts exposed an optional shape-driven
    // `return_length` input. Keep this small compatibility buffer so those
    // plans can still be loaded; current realtime plans use compile-time
    // static tail geometry and never bind it.
    synth_return_length: CudaBuffer,
    synth_tail_controls: bool,
    synth_tail_mode: bool,
    // Reused host staging for the Synth stochastic latent/source inputs.
    // RVC samples both tensors from a standard normal distribution on every
    // inference; keeping the vectors allocated avoids allocator churn while
    // the PRNG state advances between callbacks.
    host_rnd_active: Vec<f32>,
    host_noise: Vec<f32>,
    random_state: u64,
    last_sid: Option<i32>,
    last_p_len: Option<i32>,
    last_synth_return_length: Option<i32>,
    debug_intermediates: bool,
    rmvpe_debug_outputs: bool,
    // Resolved output lengths are deterministic for a given profile shape.
    // Keep them on the host so steady callbacks do not query TensorRT's shape
    // machine through FFI on every invocation.
    hubert_frame_shape: Option<(usize, usize)>,
    pitch_frame_shape: Option<(usize, bool, usize)>,
    shape_key: Option<PipelineShapeKey>,
    native_cuda_graphs: bool,
    graph_mode: GraphReplayMode,
    native_graph_shape: Option<PipelineShapeKey>,
    native_graph_captures: u64,
    native_graph_replays: u64,
    native_graph_invalidations: u64,
    cuda_graphs: bool,
    external_graph_capability_checked: bool,
    external_graph_cache: Vec<ExternalGraphEntry>,
    external_graph_cache_capacity: usize,
    external_graph_tick: u64,
    graph_captures: u64,
    graph_replays: u64,
    graph_invalidations: u64,
    graph_cache_hits: u64,
    graph_cache_misses: u64,
    graph_evictions: u64,
    hybrid_cuda_graphs: bool,
    hybrid_graph_capability_checked: bool,
    hybrid_acoustic_capturable: bool,
    hybrid_decode_capturable: bool,
    hybrid_graph_cache: Vec<HybridGraphEntry>,
}

impl RvcTrtPipeline {
    pub fn enable_layer_profiling(&mut self, enabled: bool) {
        self.hubert.enable_profiling(enabled);
        self.rmvpe_realtime.enable_profiling(enabled);
        self.rmvpe_full.enable_profiling(enabled);
        self.frontend.enable_profiling(enabled);
        self.synth.enable_profiling(enabled);
    }

    pub fn layer_timings(
        &mut self,
    ) -> std::collections::BTreeMap<&'static str, Vec<(String, f64)>> {
        std::collections::BTreeMap::from([
            ("hubert", self.hubert.layer_timings()),
            ("rmvpe_realtime", self.rmvpe_realtime.layer_timings()),
            ("rmvpe_full", self.rmvpe_full.layer_timings()),
            ("frontend", self.frontend.layer_timings()),
            ("synth", self.synth.layer_timings()),
        ])
    }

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
        let mut hubert = OwnedContext::create_with_cuda_graphs(hubert_runtime, native_cuda_graphs)?;
        let mut rmvpe_realtime =
            OwnedContext::create_with_cuda_graphs(rmvpe_realtime_runtime, native_cuda_graphs)?;
        let mut rmvpe_full =
            OwnedContext::create_with_cuda_graphs(rmvpe_full_runtime, native_cuda_graphs)?;
        let mut frontend =
            OwnedContext::create_with_cuda_graphs(frontend_runtime, native_cuda_graphs)?;
        let mut synth = OwnedContext::create_with_cuda_graphs(synth_runtime, native_cuda_graphs)?;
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
        // The external path remains requested until the first concrete shape
        // and all tensor bindings have been installed.  The parallel path is
        // deliberately restricted to TensorRT-RTX's native graph strategy;
        // a host-side CUDA stream capture cannot contain the synchronization
        // between the two acoustic streams.
        let external_cuda_graphs = graph_mode == GraphReplayMode::WholePipeline;
        let hybrid_cuda_graphs = graph_mode == GraphReplayMode::HybridSubgraphs;
        let parallel_acoustic =
            native_cuda_graphs && !external_cuda_graphs && runtime_config.parallel_acoustic;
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
            )?)
        } else {
            None
        };
        let rmvpe_max_padded_frames = (p.max_pitch_frames as usize).div_ceil(32) * 32;
        let pitch_cache = alloc(RVC_F0_CACHE_FRAMES * 4)?;
        let pitch_cache_scratch = alloc(RVC_F0_CACHE_FRAMES * 4)?;
        pitch_cache.zero()?;
        pitch_cache_scratch.zero()?;
        let pipeline = Self {
            config,
            profile: p.clone(),
            hubert,
            rmvpe_realtime,
            rmvpe_full,
            frontend,
            synth,
            stream,
            acoustic_hubert_stream,
            acoustic_rmvpe_stream,
            parallel_acoustic,
            runtime_config,
            diagnostics,
            rmvpe_external_stft,
            cufft_frontends,
            stage_events,
            waveform: alloc(p.max_samples as usize * 4)?,
            waveform_host_ring: PinnedHostRing::new(3, p.max_samples as usize * 4)?,
            // One inference can upload ratio, p_len, return_length and sid.
            // None of those pinned slots may be reused before stream completion.
            control_host_ring: PinnedHostRing::new(4, std::mem::size_of::<i32>())?,
            audio_host_ring: PinnedHostRing::new(3, p.max_rvc_frames as usize * up * 4)?,
            threshold: alloc(4)?,
            hubert_features: alloc(p.max_hubert_frames as usize * feature_width * 4)?,
            retrieval,
            retrieval_protection,
            retrieval_ratio: alloc(4)?,
            last_retrieval_ratio: 0.0,
            pending_retrieval_ratio: None,
            protect_value: 0.33,
            active_hubert_frames: 0,
            active_rvc_frames: 0,
            active_pitch_frames: 0,
            active_streaming_pitch: false,
            pitch_matcher: DevicePitchMatcher::new(
                p.max_pitch_frames.max(p.max_rvc_frames) as usize
            )?,
            pitchf_raw: alloc(p.max_pitch_frames as usize * 4)?,
            rmvpe_magnitude: alloc(p.max_pitch_frames as usize * 513 * 4)?,
            p_len: alloc(4)?,
            sid: alloc(4)?,
            feats: alloc(p.max_rvc_frames as usize * feature_width * 4)?,
            pitch: alloc(p.max_rvc_frames as usize * 4)?,
            pitchf: alloc(p.max_rvc_frames as usize * 4)?,
            rmvpe_debug_mel: alloc(p.max_pitch_frames as usize * 128 * 4)?,
            rmvpe_debug_bottleneck: alloc(512 * (rmvpe_max_padded_frames / 32) * 4 * 4)?,
            rmvpe_debug_unet: alloc(rmvpe_max_padded_frames * 16 * 128 * 4)?,
            rmvpe_debug_gru: alloc(rmvpe_max_padded_frames * 512 * 4)?,
            rmvpe_debug_logits: alloc(rmvpe_max_padded_frames * 360 * 4)?,
            pitch_cache,
            pitch_cache_scratch,
            pitch_cache_initialized: false,
            rnd: alloc(latent * p.max_rvc_frames as usize * 4)?,
            nsf_noise: alloc(p.max_rvc_frames as usize * up * 4)?,
            audio: alloc(p.max_rvc_frames as usize * up * 4)?,
            synth_return_length: alloc(4)?,
            synth_tail_controls,
            synth_tail_mode: artifacts.synth_tail_mode,
            host_rnd_active: Vec::with_capacity(latent * p.max_rvc_frames as usize),
            host_noise: Vec::with_capacity(p.max_rvc_frames as usize * up),
            random_state: SYNTH_RANDOM_SEED,
            last_sid: None,
            last_p_len: None,
            last_synth_return_length: None,
            debug_intermediates,
            rmvpe_debug_outputs,
            hubert_frame_shape: None,
            pitch_frame_shape: None,
            shape_key: None,
            native_cuda_graphs,
            graph_mode,
            native_graph_shape: None,
            native_graph_captures: 0,
            native_graph_replays: 0,
            native_graph_invalidations: 0,
            cuda_graphs: external_cuda_graphs,
            external_graph_capability_checked: false,
            external_graph_cache: Vec::with_capacity(graph_cache_capacity),
            external_graph_cache_capacity: graph_cache_capacity,
            external_graph_tick: 0,
            graph_captures: 0,
            graph_replays: 0,
            graph_invalidations: 0,
            graph_cache_hits: 0,
            graph_cache_misses: 0,
            graph_evictions: 0,
            hybrid_cuda_graphs,
            hybrid_graph_capability_checked: false,
            hybrid_acoustic_capturable: false,
            hybrid_decode_capturable: false,
            hybrid_graph_cache: Vec::with_capacity(graph_cache_capacity),
        };
        pipeline.threshold.upload_f32(&[0.03_f32])?;
        pipeline.retrieval_ratio.upload_f32(&[0.0_f32])?;
        Ok(pipeline)
    }

    pub fn has_retrieval_index(&self) -> bool {
        self.retrieval.is_some()
    }

    /// Called after worker ownership returns to the control plane, never from
    /// an audio callback or inference enqueue.
    pub fn persist_runtime_caches(&mut self) {
        for context in [
            &mut self.hubert,
            &mut self.rmvpe_realtime,
            &mut self.rmvpe_full,
            &mut self.frontend,
            &mut self.synth,
        ] {
            context.persist_runtime_cache();
        }
    }

    /// Stage the RVC feature index blend ratio for the next inference. Repeated
    /// idle edits collapse to one upload at a fixed device address, so they
    /// cannot overwrite in-flight staging slots or invalidate a CUDA graph.
    pub fn set_retrieval_ratio(&mut self, ratio: f32) -> Result<(), NativeBuildError> {
        if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
            return Err(NativeBuildError::Argument(
                "retrieval ratio must be finite and in [0, 1]".into(),
            ));
        }
        if ratio > 0.0 && self.retrieval.is_none() {
            return Err(NativeBuildError::Argument(
                "retrieval ratio is non-zero but no FAISS index is loaded".into(),
            ));
        }
        self.pending_retrieval_ratio = (ratio != self.last_retrieval_ratio).then_some(ratio);
        Ok(())
    }

    /// Set unvoiced protection without changing captured graph bindings.
    /// Values >= 0.5 disable protection, matching the shared conversion API.
    pub fn set_protect(&mut self, value: f32) -> Result<(), NativeBuildError> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(NativeBuildError::Argument(
                "protect must be finite and in [0,1]".into(),
            ));
        }
        self.protect_value = value;
        Ok(())
    }

    /// Change pitch controls while idle; captured graphs read stable device
    /// scalars and the existing frontend plan remains usable.
    pub fn set_pitch_controls(
        &mut self,
        manual: f32,
        policy: vocal_types::AutoPitchConfig,
    ) -> Result<(), NativeBuildError> {
        self.pitch_matcher.set(manual, policy)
    }

    /// Enable intermediate downloads for parity/debug reports. Keep this off
    /// in a live converter so only the final waveform crosses D2H.
    pub fn enable_debug_intermediates(&mut self, enabled: bool) {
        self.debug_intermediates = enabled;
    }

    /// Enable or disable application-level CUDA Graph replay. Changing this
    /// setting invalidates the current executable and leaves the TensorRT
    /// eager path available for the next call.
    pub fn enable_cuda_graphs(&mut self, enabled: bool) {
        let external_enabled = enabled && self.graph_mode == GraphReplayMode::WholePipeline;
        let hybrid_enabled = enabled && self.graph_mode == GraphReplayMode::HybridSubgraphs;
        if self.cuda_graphs != external_enabled || self.hybrid_cuda_graphs != hybrid_enabled {
            self.external_graph_cache.clear();
            self.hybrid_graph_cache.clear();
            self.graph_invalidations = self.graph_invalidations.saturating_add(1);
            self.external_graph_capability_checked = false;
            self.hybrid_graph_capability_checked = false;
            self.hybrid_acoustic_capturable = false;
            self.hybrid_decode_capturable = false;
        }
        // Native TensorRT graph mode is selected at context creation and is
        // intentionally immutable. This setter controls only application-level
        // whole/hybrid replay; callers choose the mode before loading through
        // `PipelineRuntimeConfig::graph_mode`.
        self.cuda_graphs = external_enabled;
        self.hybrid_cuda_graphs = hybrid_enabled;
    }

    pub fn cuda_graph_stats(&self) -> RvcCudaGraphStats {
        RvcCudaGraphStats {
            mode: self.graph_mode,
            enabled: self.native_cuda_graphs || self.cuda_graphs || self.hybrid_cuda_graphs,
            parallel_acoustic: self.parallel_acoustic,
            native_strategy: self.native_cuda_graphs,
            external_strategy: self.cuda_graphs || self.hybrid_cuda_graphs,
            native_captures: self.native_graph_captures,
            native_replays: self.native_graph_replays,
            native_invalidations: self.native_graph_invalidations,
            captures: self.graph_captures,
            replays: self.graph_replays,
            invalidations: self.graph_invalidations,
            graph_cache_entries: self.external_graph_cache.len() + self.hybrid_graph_cache.len(),
            graph_cache_capacity: self.external_graph_cache_capacity,
            graph_cache_hits: self.graph_cache_hits,
            graph_cache_misses: self.graph_cache_misses,
            graph_evictions: self.graph_evictions,
        }
    }

    /// Reset the streaming F0 cache and the graph executable. This mirrors the
    /// reset performed by the reference realtime workers after a device/model
    /// change and prevents stale pitch context crossing sessions.
    pub fn reset_streaming_state(&mut self) -> Result<(), NativeBuildError> {
        self.pitch_matcher.reset()?;
        self.pitch_cache.zero()?;
        self.pitch_cache_scratch.zero()?;
        self.pitch_cache_initialized = false;
        self.last_sid = None;
        self.last_p_len = None;
        self.last_synth_return_length = None;
        self.random_state = SYNTH_RANDOM_SEED;
        self.shape_key = None;
        self.native_graph_shape = None;
        self.native_graph_invalidations = self.native_graph_invalidations.saturating_add(1);
        self.external_graph_cache.clear();
        self.hybrid_graph_cache.clear();
        self.external_graph_capability_checked = false;
        self.hybrid_graph_capability_checked = false;
        self.hybrid_acoustic_capturable = false;
        self.hybrid_decode_capturable = false;
        self.graph_invalidations = self.graph_invalidations.saturating_add(1);
        Ok(())
    }

    /// Run one complete waveform window through HuBERT, RMVPE, frontend, and
    /// Synth. `waveform` is the entire inference window in internal 16 kHz
    /// samples. This uses full-window F0 extraction. A full-context Synth plan
    /// returns the valid offline prefix; a static realtime plan always emits
    /// its compiled tail, described by `synth_skip_head`/`synth_output_frames`.
    /// File conversion through a static plan must use the streaming engine
    /// adapter, which advances by playback blocks and retains input history.
    pub fn process(
        &mut self,
        waveform: &[f32],
        sid: i32,
    ) -> Result<RvcTrtOutput, NativeBuildError> {
        self.process_inner(waveform, sid, None)
    }

    /// Realtime entry point matching RVC WebUI/Applio's stateful worker. The
    /// full HuBERT window is retained, RMVPE consumes the fixed recent
    /// context, and its 3:-1 output is appended to a 1024-frame device cache.
    /// The Synth binding receives the complete RVC context. The host adapter
    /// crops the generated waveform after `skip_head`, then performs SOLA and
    /// publishes the callback block. This is intentionally equivalent to the
    /// reference workers' full-context encoder followed by tail decoding; a
    /// tail-only Synth input would change the encoder/flow context.
    /// `advance_frames` is the number of 10 ms RVC hops represented by the new
    /// callback block.
    pub fn process_realtime(
        &mut self,
        waveform: &[f32],
        sid: i32,
        advance_frames: usize,
    ) -> Result<RvcTrtOutput, NativeBuildError> {
        if self.profile.offline || advance_frames == 0 || advance_frames > RVC_F0_CACHE_FRAMES {
            return Err(NativeBuildError::Argument(
                "realtime F0 advance must be in 1..=1024 frames".into(),
            ));
        }
        self.process_inner(waveform, sid, Some(advance_frames))
    }

    fn process_inner(
        &mut self,
        waveform: &[f32],
        sid: i32,
        realtime_advance_frames: Option<usize>,
    ) -> Result<RvcTrtOutput, NativeBuildError> {
        let trace = self.diagnostics.trace;
        let start = Instant::now();
        let p = &self.profile;
        if waveform.len() < p.min_samples as usize || waveform.len() > p.max_samples as usize {
            return Err(NativeBuildError::Argument(format!(
                "waveform length {} outside [{}..={}]",
                waveform.len(),
                p.min_samples,
                p.max_samples
            )));
        }
        if let Some(protection) = &mut self.retrieval_protection {
            protection.set_amount(self.protect_value)?;
        }
        if let Some(ratio) = self.pending_retrieval_ratio {
            self.control_host_ring
                .upload_f32(&self.retrieval_ratio, &[ratio], &self.stream)?;
            self.last_retrieval_ratio = ratio;
            self.pending_retrieval_ratio = None;
        }
        self.waveform_host_ring
            .upload_f32(&self.waveform, waveform, &self.stream)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: waveform uploaded samples={}", waveform.len());
        }
        let upload_ms = start.elapsed().as_secs_f64() * 1000.0;
        let realtime_mode = realtime_advance_frames.is_some();
        let streaming_f0 = realtime_mode && self.config.uses_f0;
        let rmvpe_samples = if streaming_f0 {
            if !self.pitch_cache_initialized {
                // Prime the device cache with a full RMVPE window. The
                // realtime plan emits only the newest 28 interior frames;
                // starting it from an empty 1024-frame cache would leave the
                // first several callbacks mostly unvoiced.
                waveform.len()
            } else {
                if waveform.len() < RMVPE_REALTIME_SAMPLES {
                    return Err(NativeBuildError::Argument(format!(
                        "realtime waveform length {} is shorter than RMVPE context {}",
                        waveform.len(),
                        RMVPE_REALTIME_SAMPLES
                    )));
                }
                RMVPE_REALTIME_SAMPLES
            }
        } else {
            waveform.len()
        };
        let rmvpe_waveform = self
            .waveform
            .device_ptr_offset((waveform.len() - rmvpe_samples) * std::mem::size_of::<f32>());
        let advance_frames = realtime_advance_frames.unwrap_or(0);
        let same_waveform = self
            .shape_key
            .is_some_and(|key| key.samples == waveform.len());
        let same_rmvpe = self.shape_key.is_some_and(|key| {
            key.rmvpe_samples == rmvpe_samples && key.streaming_f0 == streaming_f0
        });
        if !same_waveform {
            self.hubert
                .set_input_shape("waveform", &[1, waveform.len() as i64])?;
        }
        // SAFETY: pipeline-owned buffers cover the configured shapes and remain live through execution.
        unsafe {
            self.hubert
                .set_tensor_address_cached("waveform", self.waveform.device_ptr())?;
            self.hubert
                .set_tensor_address_cached("features", self.hubert_features.device_ptr())?;
        }
        let hubert_frames = if let Some((samples, frames)) = self.hubert_frame_shape {
            if samples == waveform.len() {
                frames
            } else {
                let hubert_shape = self.hubert.tensor_shape("features")?;
                let frames =
                    concrete_dim(&hubert_shape, 1, hubert_frames_for_samples(waveform.len()))?;
                self.hubert_frame_shape = Some((waveform.len(), frames));
                frames
            }
        } else {
            let hubert_shape = self.hubert.tensor_shape("features")?;
            let frames = concrete_dim(&hubert_shape, 1, hubert_frames_for_samples(waveform.len()))?;
            self.hubert_frame_shape = Some((waveform.len(), frames));
            frames
        };
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: hubert frames={hubert_frames}");
        }

        let rmvpe = if streaming_f0 && rmvpe_samples == RMVPE_REALTIME_SAMPLES {
            &mut self.rmvpe_realtime
        } else {
            &mut self.rmvpe_full
        };
        if !same_rmvpe {
            if self.rmvpe_external_stft {
                rmvpe.set_input_shape(
                    "stft_magnitude",
                    &[1, 513, (rmvpe_samples / 160 + 1) as i64],
                )?;
            } else {
                rmvpe.set_input_shape("waveform", &[1, rmvpe_samples as i64])?;
            }
        }
        // SAFETY: pipeline-owned buffers cover the configured shapes and remain live through execution.
        unsafe {
            if self.rmvpe_external_stft {
                rmvpe.set_tensor_address_cached(
                    "stft_magnitude",
                    self.rmvpe_magnitude.device_ptr(),
                )?;
            } else {
                rmvpe.set_tensor_address_cached("waveform", rmvpe_waveform)?;
            }
            rmvpe.set_tensor_address_cached("threshold", self.threshold.device_ptr())?;
            rmvpe.set_tensor_address_cached("pitchf", self.pitchf_raw.device_ptr())?;
        }
        if self.rmvpe_debug_outputs {
            unsafe {
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_mel",
                    self.rmvpe_debug_mel.device_ptr(),
                )?;
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_bottleneck",
                    self.rmvpe_debug_bottleneck.device_ptr(),
                )?;
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_unet",
                    self.rmvpe_debug_unet.device_ptr(),
                )?;
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_gru",
                    self.rmvpe_debug_gru.device_ptr(),
                )?;
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_logits",
                    self.rmvpe_debug_logits.device_ptr(),
                )?;
            }
            if trace {
                tracing::trace!(target: "vocal_tensorrt",
                    "trt trace: rmvpe debug shapes mel={:?} bottleneck={:?} unet={:?} gru={:?} logits={:?}",
                    rmvpe.tensor_shape("rmvpe_debug_mel")?,
                    rmvpe.tensor_shape("rmvpe_debug_bottleneck")?,
                    rmvpe.tensor_shape("rmvpe_debug_unet")?,
                    rmvpe.tensor_shape("rmvpe_debug_gru")?,
                    rmvpe.tensor_shape("rmvpe_debug_logits")?,
                );
            }
        }
        let pitch_frames = if let Some((samples, streaming, frames)) = self.pitch_frame_shape {
            if samples == rmvpe_samples && streaming == streaming_f0 {
                frames
            } else {
                let pitch_shape = rmvpe.tensor_shape("pitchf")?;
                let frames = concrete_dim(&pitch_shape, 1, rmvpe_samples / 160 + 1)?;
                self.pitch_frame_shape = Some((rmvpe_samples, streaming_f0, frames));
                frames
            }
        } else {
            let pitch_shape = rmvpe.tensor_shape("pitchf")?;
            let frames = concrete_dim(&pitch_shape, 1, rmvpe_samples / 160 + 1)?;
            self.pitch_frame_shape = Some((rmvpe_samples, streaming_f0, frames));
            frames
        };
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: rmvpe frames={pitch_frames}");
        }

        let p_len_frames = waveform.len() / RVC_HOP_SAMPLES;
        let rvc_frames = if p.offline {
            p_len_frames.min(hubert_frames * 2).min(pitch_frames)
        } else if streaming_f0 {
            p_len_frames.min((hubert_frames + 1) * 2)
        } else {
            p_len_frames.min((hubert_frames + 1) * 2).min(pitch_frames)
        };
        if rvc_frames < p.min_rvc_frames as usize || rvc_frames > p.max_rvc_frames as usize {
            return Err(NativeBuildError::Argument(format!(
                "aligned RVC frame count {rvc_frames} outside profile"
            )));
        }
        self.active_rvc_frames = rvc_frames;
        // A fixed realtime Synth plan is compiled with a static tail crop
        // (for 44960 this is 31 frames after skipping 250 context frames).
        // The graph therefore writes only that tail even when a caller uses
        // the legacy non-realtime `process()` entry point. Keep the same crop
        // metadata in both modes so the host never downloads unwritten bytes
        // from the reusable audio buffer. Broad profiles still decode the
        // complete context for non-realtime calls.
        let (synth_skip_head, synth_return_frames) = if realtime_mode || self.synth_tail_mode {
            realtime_crop_for_samples(waveform.len(), rvc_frames)
        } else {
            (0, rvc_frames)
        };
        // Keep the full context as the Synth input. Exact realtime plans apply
        // the static skip/return crop after the encoder; broad and older plans
        // decode the full output and remain compatible with host cropping.
        let synth_frames = rvc_frames;
        let synth_min = if p.min_synth_frames > 0 {
            p.min_synth_frames as usize
        } else {
            p.min_rvc_frames as usize
        };
        let synth_max = if p.max_synth_frames > 0 {
            p.max_synth_frames as usize
        } else {
            p.max_rvc_frames as usize
        };
        if synth_frames < synth_min || synth_frames > synth_max {
            return Err(NativeBuildError::Argument(format!(
                "Synth frame count {synth_frames} outside profile [{synth_min}..={synth_max}]"
            )));
        }
        // Bind the RVC-valid prefix of F0 to the frontend in both modes.
        // RMVPE produces one boundary frame beyond p_len for the full window
        // (282 vs 281 at 44960); using the prefix makes the crop explicit in
        // the execution shape and avoids an extra dynamic shape input.
        let frontend_pitch_frames = rvc_frames;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: frontend rvc_frames={rvc_frames}");
        }
        let same_shape = self.shape_key.is_some_and(|key| {
            key.samples == waveform.len()
                && key.rmvpe_samples == rmvpe_samples
                && key.hubert_frames == hubert_frames
                && key.pitch_frames == pitch_frames
                && key.frontend_pitch_frames == frontend_pitch_frames
                && key.rvc_frames == rvc_frames
                && key.synth_frames == synth_frames
                && key.synth_skip_head == synth_skip_head
                && key.synth_return_frames == synth_return_frames
                && key.f0_advance_frames == advance_frames
                && key.streaming_f0 == streaming_f0
        });
        if !same_shape {
            self.frontend.set_input_shape(
                "hubert_features",
                &[1, hubert_frames as i64, self.config.feature_width as i64],
            )?;
            self.frontend
                .set_input_shape("pitchf_in", &[1, frontend_pitch_frames as i64])?;
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: frontend input shapes set");
        }
        for (name, buffer) in [
            ("hubert_features", &self.hubert_features),
            ("pitchf_in", &self.pitch_matcher.scaled),
            ("feats", &self.feats),
            ("pitch", &self.pitch),
            ("pitchf", &self.pitchf),
        ] {
            // SAFETY: pipeline-owned buffers cover the configured shapes and remain live through execution.
            unsafe {
                self.frontend
                    .set_tensor_address_cached(name, buffer.device_ptr())?;
            }
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: frontend addresses set");
        }
        // Estimate offline register from all RMVPE frames, including its
        // boundary frame, then let the frontend consume only the valid prefix.
        self.active_pitch_frames = if streaming_f0 {
            rvc_frames
        } else {
            pitch_frames
        };
        self.active_streaming_pitch = streaming_f0;

        let up = self
            .config
            .upsample_rates
            .iter()
            .try_fold(1usize, |v, r| v.checked_mul(*r as usize))
            .ok_or_else(|| NativeBuildError::Argument("upsample product overflow".into()))?;
        if !same_shape {
            self.synth.set_input_shape(
                "feats",
                &[1, synth_frames as i64, self.config.feature_width as i64],
            )?;
            self.synth.set_input_shape("p_len", &[1])?;
            self.synth.set_input_shape("sid", &[1])?;
            if self.synth_tail_controls {
                self.synth.set_input_shape("return_length", &[1])?;
            }
            self.synth.set_input_shape(
                "rnd",
                &[1, self.config.latent_channels as i64, synth_frames as i64],
            )?;
            if self.config.uses_f0 {
                self.synth
                    .set_input_shape("pitch", &[1, synth_frames as i64])?;
                self.synth
                    .set_input_shape("pitchf", &[1, synth_frames as i64])?;
                self.synth
                    .set_input_shape("nsf_noise", &[1, 1, (synth_frames * up) as i64])?;
            }
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: synth shapes set");
        }
        // Applio's offline `voice_conversion` does not append the final
        // HuBERT frame. The realtime path does append it before interpolation
        // and keeps the extra boundary frame in the context. Keep one graph
        // shape for both callers, but mask the extra offline frame and expose
        // only the valid 2x-upsampled prefix to the host.
        let valid_synth_frames = if realtime_mode {
            synth_frames
        } else {
            p_len_frames
                .min(hubert_frames.saturating_mul(2))
                .min(pitch_frames)
                .min(synth_frames)
        };
        let p_len_value = i32::try_from(valid_synth_frames)
            .map_err(|_| NativeBuildError::Argument("RVC frame length exceeds i32".into()))?;
        if self.last_p_len != Some(p_len_value) {
            self.control_host_ring.upload_bytes(
                &self.p_len,
                &p_len_value.to_le_bytes(),
                &self.stream,
            )?;
            self.last_p_len = Some(p_len_value);
        }
        if self.synth_tail_controls {
            let return_value = i32::try_from(synth_return_frames).map_err(|_| {
                NativeBuildError::Argument("Synth return length exceeds i32".into())
            })?;
            if self.last_synth_return_length != Some(return_value) {
                self.control_host_ring.upload_bytes(
                    &self.synth_return_length,
                    &return_value.to_le_bytes(),
                    &self.stream,
                )?;
                self.last_synth_return_length = Some(return_value);
            }
        }
        if self.last_sid != Some(sid) {
            self.control_host_ring
                .upload_bytes(&self.sid, &sid.to_le_bytes(), &self.stream)?;
            self.last_sid = Some(sid);
        }
        let frame_offset = 0usize;
        let latent = self.config.latent_channels as usize;
        self.host_rnd_active
            .resize(latent.saturating_mul(synth_frames), 0.0);
        fill_standard_normal(&mut self.host_rnd_active, &mut self.random_state);
        self.rnd.upload_f32(&self.host_rnd_active)?;
        if self.config.uses_f0 {
            self.host_noise.resize(synth_frames.saturating_mul(up), 0.0);
            fill_standard_normal(&mut self.host_noise, &mut self.random_state);
            self.nsf_noise.upload_f32(&self.host_noise)?;
        }
        // SAFETY: pipeline-owned buffers cover the configured shapes and remain live through execution.
        unsafe {
            self.synth.set_tensor_address_cached(
                "feats",
                self.feats.device_ptr_offset(
                    frame_offset
                        .saturating_mul(self.config.feature_width as usize)
                        .saturating_mul(4),
                ),
            )?;
            self.synth
                .set_tensor_address_cached("p_len", self.p_len.device_ptr())?;
            self.synth
                .set_tensor_address_cached("sid", self.sid.device_ptr())?;
            if self.synth_tail_controls {
                self.synth.set_tensor_address_cached(
                    "return_length",
                    self.synth_return_length.device_ptr(),
                )?;
            }
            self.synth
                .set_tensor_address_cached("rnd", self.rnd.device_ptr())?;
            self.synth
                .set_tensor_address_cached("audio", self.audio.device_ptr())?;
            if self.config.uses_f0 {
                self.synth.set_tensor_address_cached(
                    "pitch",
                    self.pitch.device_ptr_offset(frame_offset * 4),
                )?;
                self.synth.set_tensor_address_cached(
                    "pitchf",
                    self.pitchf.device_ptr_offset(frame_offset * 4),
                )?;
                self.synth.set_tensor_address_cached(
                    "nsf_noise",
                    self.nsf_noise
                        .device_ptr_offset(frame_offset.saturating_mul(up) * 4),
                )?;
            }
        }
        let graph_key = PipelineShapeKey {
            samples: waveform.len(),
            rmvpe_samples,
            hubert_frames,
            pitch_frames,
            frontend_pitch_frames,
            rvc_frames,
            synth_frames,
            synth_skip_head,
            synth_return_frames,
            f0_advance_frames: advance_frames,
            streaming_f0,
        };
        self.active_hubert_frames = hubert_frames;
        if (self.cuda_graphs && !self.external_graph_capability_checked)
            || (self.hybrid_cuda_graphs && !self.hybrid_graph_capability_checked)
        {
            // TensorRT may reject external capture for Myelin kernels,
            // blocking allocation, or data-dependent control flow. Query
            // after dynamic shapes are concrete. Hybrid mode keeps acoustic
            // and decode capability independent so one unsupported subgraph
            // can remain eager while the other still replays.
            if self.cuda_graphs {
                let capability = self
                    .hubert
                    .is_stream_capturable(&self.stream)
                    .and_then(|hubert| {
                        self.rmvpe_realtime
                            .is_stream_capturable(&self.stream)
                            .and_then(|realtime| {
                                self.rmvpe_full
                                    .is_stream_capturable(&self.stream)
                                    .map(|full| hubert && realtime && full)
                            })
                    })
                    .and_then(|both| {
                        self.frontend
                            .is_stream_capturable(&self.stream)
                            .map(|frontend| both && frontend)
                    })
                    .and_then(|both| {
                        self.synth
                            .is_stream_capturable(&self.stream)
                            .map(|synth| both && synth)
                    })
                    .unwrap_or(false);
                self.external_graph_capability_checked = true;
                if !capability {
                    self.cuda_graphs = false;
                    self.graph_invalidations = self.graph_invalidations.saturating_add(1);
                }
            }
            if self.hybrid_cuda_graphs {
                let hubert = self
                    .hubert
                    .is_stream_capturable(&self.stream)
                    .unwrap_or(false);
                let rmvpe = if streaming_f0 && rmvpe_samples == RMVPE_REALTIME_SAMPLES {
                    self.rmvpe_realtime
                        .is_stream_capturable(&self.stream)
                        .unwrap_or(false)
                } else {
                    self.rmvpe_full
                        .is_stream_capturable(&self.stream)
                        .unwrap_or(false)
                };
                let frontend = self
                    .frontend
                    .is_stream_capturable(&self.stream)
                    .unwrap_or(false);
                let synth = self
                    .synth
                    .is_stream_capturable(&self.stream)
                    .unwrap_or(false);
                self.hybrid_graph_capability_checked = true;
                self.hybrid_acoustic_capturable = hubert && rmvpe;
                self.hybrid_decode_capturable = frontend && synth;
                if !self.hybrid_acoustic_capturable && !self.hybrid_decode_capturable {
                    self.hybrid_cuda_graphs = false;
                    self.graph_invalidations = self.graph_invalidations.saturating_add(1);
                }
            }
        }
        if self.native_cuda_graphs {
            if self.native_graph_shape == Some(graph_key) {
                self.native_graph_replays = self.native_graph_replays.saturating_add(1);
            } else {
                if self.native_graph_shape.is_some() {
                    self.native_graph_invalidations =
                        self.native_graph_invalidations.saturating_add(1);
                }
                self.native_graph_shape = Some(graph_key);
                self.native_graph_captures = self.native_graph_captures.saturating_add(1);
            }
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt",
                "trt trace: enqueue sequence mode={} native={} whole={} hybrid={}",
                self.graph_mode.as_str(), self.native_cuda_graphs, self.cuda_graphs,
                self.hybrid_cuda_graphs
            );
        }
        // The external graph path uses a bounded LRU. A graph contains only
        // device operations and fixed binding addresses; H2D/D2H and scalar
        // shape bookkeeping remain outside the capture. Retaining multiple
        // entries avoids recapture when a worker alternates its normal 11200
        // and 44960 windows.
        let graph_replay = if self.cuda_graphs {
            self.external_graph_tick = self.external_graph_tick.wrapping_add(1);
            if let Some(index) = self
                .external_graph_cache
                .iter()
                .position(|entry| entry.key == graph_key)
            {
                self.external_graph_cache[index].last_used = self.external_graph_tick;
                self.external_graph_cache[index].exec.launch(&self.stream)?;
                self.graph_cache_hits = self.graph_cache_hits.saturating_add(1);
                self.graph_replays = self.graph_replays.saturating_add(1);
                true
            } else {
                self.graph_cache_misses = self.graph_cache_misses.saturating_add(1);
                false
            }
        } else if self.hybrid_cuda_graphs {
            self.external_graph_tick = self.external_graph_tick.wrapping_add(1);
            if let Some(index) = self
                .hybrid_graph_cache
                .iter()
                .position(|entry| entry.key == graph_key)
            {
                let acoustic_cached = self.hybrid_graph_cache[index].acoustic.is_some();
                if acoustic_cached {
                    self.hybrid_graph_cache[index]
                        .acoustic
                        .as_ref()
                        .expect("hybrid acoustic graph is present")
                        .launch(&self.stream)?;
                } else {
                    self.enqueue_acoustic_sequence(
                        streaming_f0,
                        pitch_frames,
                        advance_frames,
                        rmvpe_samples,
                        rmvpe_waveform,
                    )?;
                }
                let decode_cached = self.hybrid_graph_cache[index].decode.is_some();
                if decode_cached {
                    self.hybrid_graph_cache[index]
                        .decode
                        .as_ref()
                        .expect("hybrid decode graph is present")
                        .launch(&self.stream)?;
                } else {
                    self.enqueue_decode_sequence()?;
                }
                self.hybrid_graph_cache[index].last_used = self.external_graph_tick;
                self.graph_cache_hits = self.graph_cache_hits.saturating_add(1);
                self.graph_replays = self
                    .graph_replays
                    .saturating_add(u64::from(acoustic_cached) + u64::from(decode_cached));
                true
            } else {
                self.graph_cache_misses = self.graph_cache_misses.saturating_add(1);
                false
            }
        } else {
            false
        };
        if !graph_replay {
            let capture_stream = self.cuda_graphs.then(|| self.stream.share_for_capture());
            let capture = if let Some(stream) = &capture_stream {
                match stream.begin_capture() {
                    Ok(capture) => Some(capture),
                    Err(_) => {
                        self.cuda_graphs = false;
                        self.graph_invalidations = self.graph_invalidations.saturating_add(1);
                        None
                    }
                }
            } else {
                None
            };
            if let Some(capture) = capture {
                match self.enqueue_stage_sequence(
                    streaming_f0,
                    pitch_frames,
                    advance_frames,
                    rmvpe_samples,
                    rmvpe_waveform,
                ) {
                    Ok(()) => match capture.finish() {
                        Ok(exec) => {
                            if evict_lru(
                                &mut self.external_graph_cache,
                                self.external_graph_cache_capacity,
                                |entry| entry.last_used,
                            ) {
                                self.graph_evictions = self.graph_evictions.saturating_add(1);
                            }
                            self.external_graph_cache.push(ExternalGraphEntry {
                                key: graph_key,
                                exec,
                                last_used: self.external_graph_tick,
                            });
                            self.graph_captures = self.graph_captures.saturating_add(1);
                            self.external_graph_cache
                                .last()
                                .expect("graph cache insertion succeeded")
                                .exec
                                .launch(&self.stream)?;
                            self.graph_replays = self.graph_replays.saturating_add(1);
                        }
                        Err(_) => {
                            self.cuda_graphs = false;
                            self.graph_invalidations = self.graph_invalidations.saturating_add(1);
                            self.enqueue_stage_sequence(
                                streaming_f0,
                                pitch_frames,
                                advance_frames,
                                rmvpe_samples,
                                rmvpe_waveform,
                            )?;
                        }
                    },
                    Err(_) => {
                        // TensorRT-RTX engines can reject stream capture (the
                        // Myelin runner reports this at enqueue time). The
                        // capture guard aborts the stream and we replay the
                        // same fixed bindings eagerly once, then disable
                        // capture for this pipeline instance.
                        drop(capture);
                        self.cuda_graphs = false;
                        self.graph_invalidations = self.graph_invalidations.saturating_add(1);
                        self.enqueue_stage_sequence(
                            streaming_f0,
                            pitch_frames,
                            advance_frames,
                            rmvpe_samples,
                            rmvpe_waveform,
                        )?;
                    }
                }
            } else if self.hybrid_cuda_graphs {
                let captured = self.capture_hybrid_graph(graph_key, rmvpe_waveform)?;
                if !captured {
                    self.hybrid_cuda_graphs = false;
                    self.graph_invalidations = self.graph_invalidations.saturating_add(1);
                    self.enqueue_stage_sequence(
                        streaming_f0,
                        pitch_frames,
                        advance_frames,
                        rmvpe_samples,
                        rmvpe_waveform,
                    )?;
                }
            } else {
                self.enqueue_stage_sequence(
                    streaming_f0,
                    pitch_frames,
                    advance_frames,
                    rmvpe_samples,
                    rmvpe_waveform,
                )?;
            }
        }
        // Queue the final audio copy on the same stream before synchronizing.
        // Pageable cudaMemcpy after synchronization adds a second host-side
        // synchronization point on every callback.  A pinned ring keeps the
        // copy ordered with the graph while retaining an owned Vec API.
        // Static realtime plans emit only `synth_return_frames`; downloading
        // `synth_frames` here would include stale data from the previous
        // enqueue and is heard as broadband/mechanical noise by offline
        // callers that use `process()`.
        let audio_frames = if self.synth_tail_mode {
            synth_return_frames
        } else if !realtime_mode {
            valid_synth_frames
        } else {
            synth_frames
        };
        let audio_samples = audio_frames
            .checked_mul(up)
            .ok_or_else(|| NativeBuildError::Argument("audio sample length overflow".into()))?;
        let audio_bytes_len = audio_samples
            .checked_mul(4)
            .ok_or_else(|| NativeBuildError::Argument("audio byte length overflow".into()))?;
        if !same_shape {
            // Validate the actual plan binding as well as the manifest. A
            // stale or mismatched manifest must never make us expose the
            // unwritten portion of the reusable audio allocation.
            validate_audio_binding(&self.synth.tensor_shape("audio")?, audio_samples)?;
        }
        let async_audio_d2h = self.runtime_config.async_audio_d2h;
        let audio_host_slot = if self.debug_intermediates || !async_audio_d2h {
            None
        } else {
            Some(self.audio_host_ring.download_bytes_async(
                &self.audio,
                audio_bytes_len,
                &self.stream,
            )?)
        };
        self.stream.synchronize()?;
        self.shape_key = Some(graph_key);
        let hubert_enqueue_ms = self
            .stage_events
            .hubert_start
            .elapsed(&self.stage_events.hubert_end)?;
        let retrieval_enqueue_ms = if self.retrieval.is_some() {
            self.stage_events
                .retrieval_start
                .elapsed(&self.stage_events.retrieval_end)?
        } else {
            0.0
        };
        let rmvpe_enqueue_ms = self
            .stage_events
            .rmvpe_start
            .elapsed(&self.stage_events.rmvpe_end)?;
        let frontend_enqueue_ms = self
            .stage_events
            .frontend_start
            .elapsed(&self.stage_events.frontend_end)?;
        let synth_enqueue_ms = self
            .stage_events
            .synth_start
            .elapsed(&self.stage_events.synth_end)?;
        let mut audio = vec![0_f32; audio_samples];
        if let Some(slot) = audio_host_slot {
            self.audio_host_ring.copy_f32(slot, &mut audio)?;
        } else {
            self.audio.download_f32(&mut audio)?;
        }
        let (
            hubert_features,
            rvc_features,
            pitchf,
            aligned_pitchf,
            pitch,
            rmvpe_mel,
            rmvpe_bottleneck,
            rmvpe_unet,
            rmvpe_gru,
            rmvpe_logits,
        ) = if self.debug_intermediates {
            let download =
                |buffer: &CudaBuffer, elements: usize| -> Result<Vec<f32>, NativeBuildError> {
                    let mut values = vec![0.; elements];
                    buffer.download_f32(&mut values)?;
                    Ok(values)
                };
            let width = self.config.feature_width as usize;
            let features = download(&self.hubert_features, hubert_frames * width)?;
            let rvc_features = download(&self.feats, rvc_frames * width)?;
            let raw_pitch = download(&self.pitchf_raw, pitch_frames.min(rvc_frames))?;
            let aligned_pitchf = download(&self.pitchf, rvc_frames)?;
            let mut pitch_bytes = vec![0_u8; rvc_frames * 4];
            self.pitch.download_bytes(&mut pitch_bytes)?;
            let coarse = pitch_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect();
            let (rmvpe_mel, rmvpe_bottleneck, rmvpe_unet, rmvpe_gru, rmvpe_logits) =
                if self.rmvpe_debug_outputs {
                    let bottleneck_frames = pitch_frames.div_ceil(32);
                    let padded_pitch_frames = bottleneck_frames * 32;
                    let mel = download(&self.rmvpe_debug_mel, pitch_frames * 128)?;
                    let bottleneck =
                        download(&self.rmvpe_debug_bottleneck, 512 * bottleneck_frames * 4)?;
                    let unet = download(&self.rmvpe_debug_unet, padded_pitch_frames * 16 * 128)?;
                    let gru = download(&self.rmvpe_debug_gru, padded_pitch_frames * 512)?;
                    let logits = download(&self.rmvpe_debug_logits, padded_pitch_frames * 360)?;
                    (
                        Some(mel),
                        Some(bottleneck),
                        Some(unet),
                        Some(gru),
                        Some(logits),
                    )
                } else {
                    (None, None, None, None, None)
                };
            (
                Some(features),
                Some(rvc_features),
                Some(raw_pitch),
                Some(aligned_pitchf),
                Some(coarse),
                rmvpe_mel,
                rmvpe_bottleneck,
                rmvpe_unet,
                rmvpe_gru,
                rmvpe_logits,
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None)
        };
        let non_finite = audio.iter().any(|v| !v.is_finite())
            || hubert_features
                .as_ref()
                .is_some_and(|v| v.iter().any(|x| !x.is_finite()))
            || pitchf
                .as_ref()
                .is_some_and(|v| v.iter().any(|x| !x.is_finite()));
        if non_finite && !self.diagnostics.allow_nonfinite {
            return Err(NativeBuildError::Api(
                "TensorRT pipeline produced non-finite output".into(),
            ));
        }
        if streaming_f0 {
            self.pitch_cache_initialized = true;
        }
        Ok(RvcTrtOutput {
            audio,
            hubert_features,
            rvc_features,
            pitchf,
            aligned_pitchf,
            pitch,
            synth_random: self
                .debug_intermediates
                .then(|| self.host_rnd_active.clone()),
            synth_noise: (self.debug_intermediates && self.config.uses_f0)
                .then(|| self.host_noise.clone()),
            valid_synth_frames,
            synth_skip_head: if self.synth_tail_mode {
                synth_skip_head
            } else {
                0
            },
            synth_output_frames: audio_frames,
            rmvpe_mel,
            rmvpe_bottleneck,
            rmvpe_unet,
            rmvpe_gru,
            rmvpe_logits,
            hubert_frames,
            pitch_frames,
            rvc_frames,
            synth_frames,
            timings: RvcTrtTimings {
                upload_ms,
                hubert_enqueue_ms,
                retrieval_enqueue_ms,
                rmvpe_enqueue_ms,
                frontend_enqueue_ms,
                synth_enqueue_ms,
                total_ms: start.elapsed().as_secs_f64() * 1000.0,
            },
        })
    }
}

fn evict_lru<T>(entries: &mut Vec<T>, capacity: usize, last_used: impl Fn(&T) -> u64) -> bool {
    if entries.len() < capacity {
        return false;
    }
    let (oldest, _) = entries
        .iter()
        .enumerate()
        .min_by_key(|(_, entry)| last_used(entry))
        .expect("graph caches have nonzero capacity");
    entries.swap_remove(oldest);
    true
}

fn concrete_dim(shape: &[i64], axis: usize, fallback: usize) -> Result<usize, NativeBuildError> {
    let value = shape.get(axis).copied().unwrap_or(-1);
    if value > 0 {
        usize::try_from(value)
            .map_err(|_| NativeBuildError::Argument("tensor dimension overflow".into()))
    } else {
        Ok(fallback)
    }
}

fn validate_audio_binding(shape: &[i64], requested: usize) -> Result<(), NativeBuildError> {
    let written = shape.iter().try_fold(1usize, |size, &dim| {
        usize::try_from(dim)
            .ok()
            .filter(|&dim| dim > 0)?
            .checked_mul(size)
    });
    if shape.is_empty() || written.is_none_or(|written| requested == 0 || requested > written) {
        return Err(NativeBuildError::Argument(format!(
            "Synth audio binding {shape:?} cannot supply {requested} samples; check pipeline crop metadata"
        )));
    }
    Ok(())
}

fn fill_standard_normal(values: &mut [f32], state: &mut u64) {
    for pair in values.chunks_mut(2) {
        let u1 = next_uniform(state);
        let u2 = next_uniform(state);
        let radius = (-2.0_f32 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        pair[0] = radius * angle.cos();
        if let Some(value) = pair.get_mut(1) {
            *value = radius * angle.sin();
        }
    }
}

fn next_uniform(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    ((*state >> 32) as f32 + 1.0) / 4_294_967_297.0
}

#[cfg(test)]
mod tests;
