//! End-to-end CUDA pipeline for the waveform HuBERT/RMVPE exports and the
//! source-independent VFRM Synth graph.
//!
//! Acoustic stages can run serially or on separate CUDA streams. Intermediate
//! activations stay on the device unless diagnostic downloads are enabled.

mod artifacts;
mod bindings;
mod buffers;
mod execution;
mod graph_cache;
mod load;
mod output;
mod profile;
mod rolling_f0;
mod stages;

pub use artifacts::{PlanBuildProgress, RvcTrtPipelineArtifacts};
pub use profile::{RvcRealtimeConfig, RvcTrtProfile};

use crate::{
    CudaBuffer, CudaStream, GpuRetrievalIndex, NativeBuildError, OwnedContext,
    config::{DiagnosticsConfig, GraphReplayMode, PipelineRuntimeConfig},
    cufft::CufftFrontend,
    pitch_matching::DevicePitchMatcher,
    retrieval::protection::RetrievalProtection,
    timing::CudaEvent,
};
use buffers::{AcousticInputBuffers, RmvpeDebugBuffers, StageBuffers, SynthState};
use graph_cache::GraphCacheState;
use rolling_f0::RollingF0State;
use serde::{Deserialize, Serialize};
use vocal_model::RvcSynthConfig;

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
    protect_active: bool,
}

struct StageEvents {
    waveform_ready: CudaEvent,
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

struct StageContexts {
    hubert: OwnedContext,
    rmvpe_realtime: OwnedContext,
    rmvpe_full: OwnedContext,
    frontend: OwnedContext,
    synth: OwnedContext,
    // Drop activation storage after every borrowing context.
    _workspace: CudaBuffer,
    _parallel_hubert: Option<CudaBuffer>,
}

struct StageStreams {
    main: CudaStream,
    hubert: CudaStream,
    rmvpe: CudaStream,
    parallel_acoustic: bool,
}

struct RetrievalState {
    index: Option<GpuRetrievalIndex>,
    protection: Option<RetrievalProtection>,
    ratio: CudaBuffer,
    last_ratio: f32,
    pending_ratio: Option<f32>,
    protect: f32,
}

impl RetrievalState {
    fn protect_active(&self) -> bool {
        self.protection.is_some() && self.last_ratio > 0. && self.protect < 0.5
    }
}

struct ActiveFrames {
    hubert: usize,
    rvc: usize,
    pitch: usize,
    waveform_samples: usize,
    streaming_pitch: bool,
}

struct BindingShapes {
    // Resolved output lengths are deterministic for a given profile shape.
    // Keep them on the host so steady callbacks do not query TensorRT's shape
    // machine through FFI on every invocation.
    hubert_frame_shape: Option<(usize, usize)>,
    pitch_frame_shape: Option<(usize, bool, usize)>,
    key: Option<PipelineShapeKey>,
}

// Rust drops fields in declaration order (top to bottom). Keep CUDA resource
// groups in strict teardown order: graphs -> cuFFT -> TensorRT contexts ->
// events & device buffers -> CUDA streams last.
pub struct RvcTrtPipeline {
    pub config: RvcSynthConfig,
    pub profile: RvcTrtProfile,
    graphs: GraphCacheState,
    cufft_frontends: Vec<(usize, CufftFrontend)>,
    contexts: StageContexts,
    audio_workspace: Vec<f32>,
    stage_events: StageEvents,
    input: AcousticInputBuffers,
    retrieval: RetrievalState,
    pitch_matcher: DevicePitchMatcher,
    bindings: StageBuffers,
    debug_buffers: Option<RmvpeDebugBuffers>,
    rolling_f0: RollingF0State,
    synthesis: SynthState,
    streams: StageStreams,
    runtime_config: PipelineRuntimeConfig,
    diagnostics: DiagnosticsConfig,
    rmvpe_external_stft: bool,
    active: ActiveFrames,
    debug_intermediates: bool,
    rmvpe_debug_outputs: bool,
    shapes: BindingShapes,
}

impl RvcTrtPipeline {
    pub fn enable_layer_profiling(&mut self, enabled: bool) {
        self.contexts.hubert.enable_profiling(enabled);
        self.contexts.rmvpe_realtime.enable_profiling(enabled);
        self.contexts.rmvpe_full.enable_profiling(enabled);
        self.contexts.frontend.enable_profiling(enabled);
        self.contexts.synth.enable_profiling(enabled);
    }

    pub fn layer_timings(
        &mut self,
    ) -> std::collections::BTreeMap<&'static str, Vec<(String, f64)>> {
        std::collections::BTreeMap::from([
            ("hubert", self.contexts.hubert.layer_timings()),
            (
                "rmvpe_realtime",
                self.contexts.rmvpe_realtime.layer_timings(),
            ),
            ("rmvpe_full", self.contexts.rmvpe_full.layer_timings()),
            ("frontend", self.contexts.frontend.layer_timings()),
            ("synth", self.contexts.synth.layer_timings()),
        ])
    }
    pub fn has_retrieval_index(&self) -> bool {
        self.retrieval.index.is_some()
    }

    /// Called after worker ownership returns to the control plane, never from
    /// an audio callback or inference enqueue.
    pub fn persist_runtime_caches(&mut self) {
        for context in [
            &mut self.contexts.hubert,
            &mut self.contexts.rmvpe_realtime,
            &mut self.contexts.rmvpe_full,
            &mut self.contexts.frontend,
            &mut self.contexts.synth,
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
        if ratio > 0.0 && self.retrieval.index.is_none() {
            return Err(NativeBuildError::Argument(
                "retrieval ratio is non-zero but no FAISS index is loaded".into(),
            ));
        }
        self.retrieval.pending_ratio = (ratio != self.retrieval.last_ratio).then_some(ratio);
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
        self.retrieval.protect = value;
        Ok(())
    }

    /// Change pitch controls while idle; captured graphs read stable device
    /// scalars and the existing frontend plan remains usable.
    pub fn set_pitch_controls(
        &mut self,
        manual: f32,
        policy: vocal_types::AutoPitchConfig,
    ) -> Result<(), NativeBuildError> {
        self.pitch_matcher.set(manual, policy, &self.streams.main)
    }

    /// Unlock only the automatic pitch-matching state so the next voiced speech
    /// frames recalibrate without disturbing rolling F0 history or CUDA graphs.
    pub fn reset_pitch_matching(&mut self) -> Result<(), NativeBuildError> {
        self.reset_pitch_matching_with_pending_samples(0)
    }

    /// Unlock automatic pitch matching and skip `pending_samples_16k` already
    /// buffered by the caller prior to the recalibration request.
    pub fn reset_pitch_matching_with_pending_samples(
        &mut self,
        pending_samples_16k: usize,
    ) -> Result<(), NativeBuildError> {
        self.pitch_matcher
            .recalibrate(pending_samples_16k, &self.streams.main)
    }

    /// Return the downloaded buffer to the pipeline for the next block.
    pub fn recycle_audio(&mut self, audio: Vec<f32>) {
        self.audio_workspace = audio;
    }

    /// Enable intermediate downloads for parity/debug reports. Keep this off
    /// in a live converter so only the final waveform crosses D2H.
    pub fn enable_debug_intermediates(&mut self, enabled: bool) {
        self.debug_intermediates = enabled;
    }

    /// Reset the streaming F0 cache and the graph executable. This mirrors the
    /// reset performed by the reference realtime workers after a device/model
    /// change and prevents stale pitch context crossing sessions.
    pub fn reset_streaming_state(&mut self) -> Result<(), NativeBuildError> {
        self.pitch_matcher.reset(&self.streams.main)?;
        self.rolling_f0.cache.zero_async(&self.streams.main)?;
        self.rolling_f0.scratch.zero_async(&self.streams.main)?;
        self.rolling_f0.initialized = false;
        self.synthesis.last_sid = None;
        self.synthesis.last_p_len = None;
        self.synthesis.last_synth_return_length = None;
        self.synthesis.random_state = SYNTH_RANDOM_SEED;
        self.shapes.key = None;
        self.graphs.reset();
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
        self.process_realtime_samples(
            waveform,
            sid,
            advance_frames,
            advance_frames.saturating_mul(160),
        )
    }

    /// Realtime entry point that also supplies the exact 16 kHz sample advance
    /// (`advance_samples_16k`) independently of RMVPE's rounded `advance_frames`
    /// so post-recalibration freshness stays sample-accurate on non-integral
    /// chunks (e.g. `8,192` samples on the `11,200`-sample profile).
    pub fn process_realtime_samples(
        &mut self,
        waveform: &[f32],
        sid: i32,
        advance_frames: usize,
        advance_samples_16k: usize,
    ) -> Result<RvcTrtOutput, NativeBuildError> {
        if self.profile.offline || advance_frames == 0 || advance_frames > RVC_F0_CACHE_FRAMES {
            return Err(NativeBuildError::Argument(
                "realtime F0 advance must be in 1..=1024 frames".into(),
            ));
        }
        self.process_inner(waveform, sid, Some((advance_frames, advance_samples_16k)))
    }
}

#[cfg(test)]
mod tests;
