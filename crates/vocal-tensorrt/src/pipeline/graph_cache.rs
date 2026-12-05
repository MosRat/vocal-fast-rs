use super::{PipelineShapeKey, RMVPE_REALTIME_SAMPLES, RvcCudaGraphStats, RvcTrtPipeline};
use crate::{CudaGraphExec, NativeBuildError, config::GraphReplayMode};

pub(super) struct GraphCacheState {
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

impl GraphCacheState {
    pub(super) fn new(graph_mode: GraphReplayMode, graph_cache_capacity: usize) -> Self {
        let native_cuda_graphs = graph_mode == GraphReplayMode::NativeSubgraphs;
        let external_cuda_graphs = graph_mode == GraphReplayMode::WholePipeline;
        let hybrid_cuda_graphs = graph_mode == GraphReplayMode::HybridSubgraphs;
        Self {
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
        }
    }

    pub(super) fn reset(&mut self) {
        self.native_graph_shape = None;
        self.native_graph_invalidations = self.native_graph_invalidations.saturating_add(1);
        self.external_graph_cache.clear();
        self.hybrid_graph_cache.clear();
        self.external_graph_capability_checked = false;
        self.hybrid_graph_capability_checked = false;
        self.hybrid_acoustic_capturable = false;
        self.hybrid_decode_capturable = false;
        self.graph_invalidations = self.graph_invalidations.saturating_add(1);
    }
}

impl RvcTrtPipeline {
    /// Enable or disable application-level CUDA Graph replay. Changing this
    /// setting invalidates the current executable and leaves the TensorRT
    /// eager path available for the next call.
    pub fn enable_cuda_graphs(&mut self, enabled: bool) {
        let external_enabled = enabled && self.graphs.graph_mode == GraphReplayMode::WholePipeline;
        let hybrid_enabled = enabled && self.graphs.graph_mode == GraphReplayMode::HybridSubgraphs;
        if self.graphs.cuda_graphs != external_enabled
            || self.graphs.hybrid_cuda_graphs != hybrid_enabled
        {
            self.graphs.external_graph_cache.clear();
            self.graphs.hybrid_graph_cache.clear();
            self.graphs.graph_invalidations = self.graphs.graph_invalidations.saturating_add(1);
            self.graphs.external_graph_capability_checked = false;
            self.graphs.hybrid_graph_capability_checked = false;
            self.graphs.hybrid_acoustic_capturable = false;
            self.graphs.hybrid_decode_capturable = false;
        }
        // Native TensorRT graph mode is selected at context creation and is
        // intentionally immutable. This setter controls only application-level
        // whole/hybrid replay; callers choose the mode before loading through
        // `PipelineRuntimeConfig::graph_mode`.
        self.graphs.cuda_graphs = external_enabled;
        self.graphs.hybrid_cuda_graphs = hybrid_enabled;
    }

    pub fn cuda_graph_stats(&self) -> RvcCudaGraphStats {
        RvcCudaGraphStats {
            mode: self.graphs.graph_mode,
            enabled: self.graphs.native_cuda_graphs
                || self.graphs.cuda_graphs
                || self.graphs.hybrid_cuda_graphs,
            parallel_acoustic: self.streams.parallel_acoustic,
            native_strategy: self.graphs.native_cuda_graphs,
            external_strategy: self.graphs.cuda_graphs || self.graphs.hybrid_cuda_graphs,
            native_captures: self.graphs.native_graph_captures,
            native_replays: self.graphs.native_graph_replays,
            native_invalidations: self.graphs.native_graph_invalidations,
            captures: self.graphs.graph_captures,
            replays: self.graphs.graph_replays,
            invalidations: self.graphs.graph_invalidations,
            graph_cache_entries: self.graphs.external_graph_cache.len()
                + self.graphs.hybrid_graph_cache.len(),
            graph_cache_capacity: self.graphs.external_graph_cache_capacity,
            graph_cache_hits: self.graphs.graph_cache_hits,
            graph_cache_misses: self.graphs.graph_cache_misses,
            graph_evictions: self.graphs.graph_evictions,
        }
    }

    pub(super) fn enqueue_graph(
        &mut self,
        graph_key: PipelineShapeKey,
        rmvpe_waveform: *const std::ffi::c_void,
    ) -> Result<(), NativeBuildError> {
        let PipelineShapeKey {
            streaming_f0,
            pitch_frames,
            f0_advance_frames: advance_frames,
            rmvpe_samples,
            ..
        } = graph_key;
        let trace = self.diagnostics.trace;
        if (self.graphs.cuda_graphs && !self.graphs.external_graph_capability_checked)
            || (self.graphs.hybrid_cuda_graphs && !self.graphs.hybrid_graph_capability_checked)
        {
            // TensorRT may reject external capture for Myelin kernels,
            // blocking allocation, or data-dependent control flow. Query
            // after dynamic shapes are concrete. Hybrid mode keeps acoustic
            // and decode capability independent so one unsupported subgraph
            // can remain eager while the other still replays.
            if self.graphs.cuda_graphs {
                let capability = self
                    .contexts
                    .hubert
                    .is_stream_capturable(&self.streams.main)
                    .and_then(|hubert| {
                        self.contexts
                            .rmvpe_realtime
                            .is_stream_capturable(&self.streams.main)
                            .and_then(|realtime| {
                                self.contexts
                                    .rmvpe_full
                                    .is_stream_capturable(&self.streams.main)
                                    .map(|full| hubert && realtime && full)
                            })
                    })
                    .and_then(|both| {
                        self.contexts
                            .frontend
                            .is_stream_capturable(&self.streams.main)
                            .map(|frontend| both && frontend)
                    })
                    .and_then(|both| {
                        self.contexts
                            .synth
                            .is_stream_capturable(&self.streams.main)
                            .map(|synth| both && synth)
                    })
                    .unwrap_or(false);
                self.graphs.external_graph_capability_checked = true;
                if !capability {
                    self.graphs.cuda_graphs = false;
                    self.graphs.graph_invalidations =
                        self.graphs.graph_invalidations.saturating_add(1);
                }
            }
            if self.graphs.hybrid_cuda_graphs {
                let hubert = self
                    .contexts
                    .hubert
                    .is_stream_capturable(&self.streams.main)
                    .unwrap_or(false);
                let rmvpe = if streaming_f0 && rmvpe_samples == RMVPE_REALTIME_SAMPLES {
                    self.contexts
                        .rmvpe_realtime
                        .is_stream_capturable(&self.streams.main)
                        .unwrap_or(false)
                } else {
                    self.contexts
                        .rmvpe_full
                        .is_stream_capturable(&self.streams.main)
                        .unwrap_or(false)
                };
                let frontend = self
                    .contexts
                    .frontend
                    .is_stream_capturable(&self.streams.main)
                    .unwrap_or(false);
                let synth = self
                    .contexts
                    .synth
                    .is_stream_capturable(&self.streams.main)
                    .unwrap_or(false);
                self.graphs.hybrid_graph_capability_checked = true;
                self.graphs.hybrid_acoustic_capturable = hubert && rmvpe;
                self.graphs.hybrid_decode_capturable = frontend && synth;
                if !self.graphs.hybrid_acoustic_capturable && !self.graphs.hybrid_decode_capturable
                {
                    self.graphs.hybrid_cuda_graphs = false;
                    self.graphs.graph_invalidations =
                        self.graphs.graph_invalidations.saturating_add(1);
                }
            }
        }
        if self.graphs.native_cuda_graphs {
            if self.graphs.native_graph_shape == Some(graph_key) {
                self.graphs.native_graph_replays =
                    self.graphs.native_graph_replays.saturating_add(1);
            } else {
                if self.graphs.native_graph_shape.is_some() {
                    self.graphs.native_graph_invalidations =
                        self.graphs.native_graph_invalidations.saturating_add(1);
                }
                self.graphs.native_graph_shape = Some(graph_key);
                self.graphs.native_graph_captures =
                    self.graphs.native_graph_captures.saturating_add(1);
            }
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt",
                "trt trace: enqueue sequence mode={} native={} whole={} hybrid={}",
                self.graphs.graph_mode.as_str(), self.graphs.native_cuda_graphs, self.graphs.cuda_graphs,
                self.graphs.hybrid_cuda_graphs
            );
        }
        // The external graph path uses a bounded LRU. A graph contains only
        // device operations and fixed binding addresses; H2D/D2H and scalar
        // shape bookkeeping remain outside the capture. Retaining multiple
        // entries avoids recapture when a worker alternates its normal 11200
        // and 44960 windows.
        let graph_replay = if self.graphs.cuda_graphs {
            self.graphs.external_graph_tick = self.graphs.external_graph_tick.wrapping_add(1);
            if let Some(index) = self
                .graphs
                .external_graph_cache
                .iter()
                .position(|entry| entry.key == graph_key)
            {
                self.graphs.external_graph_cache[index].last_used = self.graphs.external_graph_tick;
                self.graphs.external_graph_cache[index]
                    .exec
                    .launch(&self.streams.main)?;
                self.graphs.graph_cache_hits = self.graphs.graph_cache_hits.saturating_add(1);
                self.graphs.graph_replays = self.graphs.graph_replays.saturating_add(1);
                true
            } else {
                self.graphs.graph_cache_misses = self.graphs.graph_cache_misses.saturating_add(1);
                false
            }
        } else if self.graphs.hybrid_cuda_graphs {
            self.graphs.external_graph_tick = self.graphs.external_graph_tick.wrapping_add(1);
            if let Some(index) = self
                .graphs
                .hybrid_graph_cache
                .iter()
                .position(|entry| entry.key == graph_key)
            {
                let acoustic_cached = self.graphs.hybrid_graph_cache[index].acoustic.is_some();
                if acoustic_cached {
                    self.graphs.hybrid_graph_cache[index]
                        .acoustic
                        .as_ref()
                        .expect("hybrid acoustic graph is present")
                        .launch(&self.streams.main)?;
                } else {
                    self.enqueue_acoustic_sequence(
                        streaming_f0,
                        pitch_frames,
                        advance_frames,
                        rmvpe_samples,
                        rmvpe_waveform,
                    )?;
                }
                let decode_cached = self.graphs.hybrid_graph_cache[index].decode.is_some();
                if decode_cached {
                    self.graphs.hybrid_graph_cache[index]
                        .decode
                        .as_ref()
                        .expect("hybrid decode graph is present")
                        .launch(&self.streams.main)?;
                } else {
                    self.enqueue_decode_sequence()?;
                }
                self.graphs.hybrid_graph_cache[index].last_used = self.graphs.external_graph_tick;
                self.graphs.graph_cache_hits = self.graphs.graph_cache_hits.saturating_add(1);
                self.graphs.graph_replays = self
                    .graphs
                    .graph_replays
                    .saturating_add(u64::from(acoustic_cached) + u64::from(decode_cached));
                true
            } else {
                self.graphs.graph_cache_misses = self.graphs.graph_cache_misses.saturating_add(1);
                false
            }
        } else {
            false
        };
        if !graph_replay {
            let capture_stream = self
                .graphs
                .cuda_graphs
                .then(|| self.streams.main.share_for_capture());
            let capture = if let Some(stream) = &capture_stream {
                match stream.begin_capture() {
                    Ok(capture) => Some(capture),
                    Err(_) => {
                        self.graphs.cuda_graphs = false;
                        self.graphs.graph_invalidations =
                            self.graphs.graph_invalidations.saturating_add(1);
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
                                &mut self.graphs.external_graph_cache,
                                self.graphs.external_graph_cache_capacity,
                                |entry| entry.last_used,
                            ) {
                                self.graphs.graph_evictions =
                                    self.graphs.graph_evictions.saturating_add(1);
                            }
                            self.graphs.external_graph_cache.push(ExternalGraphEntry {
                                key: graph_key,
                                exec,
                                last_used: self.graphs.external_graph_tick,
                            });
                            self.graphs.graph_captures =
                                self.graphs.graph_captures.saturating_add(1);
                            self.graphs
                                .external_graph_cache
                                .last()
                                .expect("graph cache insertion succeeded")
                                .exec
                                .launch(&self.streams.main)?;
                            self.graphs.graph_replays = self.graphs.graph_replays.saturating_add(1);
                        }
                        Err(_) => {
                            self.graphs.cuda_graphs = false;
                            self.graphs.graph_invalidations =
                                self.graphs.graph_invalidations.saturating_add(1);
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
                        self.graphs.cuda_graphs = false;
                        self.graphs.graph_invalidations =
                            self.graphs.graph_invalidations.saturating_add(1);
                        self.enqueue_stage_sequence(
                            streaming_f0,
                            pitch_frames,
                            advance_frames,
                            rmvpe_samples,
                            rmvpe_waveform,
                        )?;
                    }
                }
            } else if self.graphs.hybrid_cuda_graphs {
                let captured = self.capture_hybrid_graph(graph_key, rmvpe_waveform)?;
                if !captured {
                    self.graphs.hybrid_cuda_graphs = false;
                    self.graphs.graph_invalidations =
                        self.graphs.graph_invalidations.saturating_add(1);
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
        Ok(())
    }

    /// Capture one serial sequence and return its executable when supported.
    /// Capture itself does not execute device work. The RAII guard aborts an
    /// unfinished capture, leaving the stream safe for an eager fallback.
    fn capture_sequence<F>(&mut self, enqueue: F) -> Result<Option<CudaGraphExec>, NativeBuildError>
    where
        F: FnOnce(&mut Self) -> Result<(), NativeBuildError>,
    {
        let capture_stream = self.streams.main.share_for_capture();
        let capture = match capture_stream.begin_capture() {
            Ok(capture) => capture,
            Err(_) => return Ok(None),
        };
        match enqueue(self) {
            Ok(()) => match capture.finish() {
                Ok(graph) => Ok(Some(graph)),
                Err(_) => Ok(None),
            },
            Err(_) => {
                // The RAII guard aborts the active capture. No device work has
                // executed, so the caller can safely enqueue the same sequence
                // eagerly or capture the other hybrid subgraph.
                drop(capture);
                Ok(None)
            }
        }
    }

    /// Capture and launch the two serial hybrid subgraphs. A failed optional
    /// capture leaves the other subgraph available, so HybridSubgraphs can
    /// still replay one graph and enqueue the other eagerly.
    pub(super) fn capture_hybrid_graph(
        &mut self,
        graph_key: PipelineShapeKey,
        rmvpe_waveform: *const std::ffi::c_void,
    ) -> Result<bool, NativeBuildError> {
        let acoustic = if self.graphs.hybrid_acoustic_capturable {
            self.capture_sequence(|pipeline| {
                pipeline.enqueue_acoustic_sequence(
                    graph_key.streaming_f0,
                    graph_key.pitch_frames,
                    graph_key.f0_advance_frames,
                    graph_key.rmvpe_samples,
                    rmvpe_waveform,
                )
            })?
        } else {
            None
        };
        let decode = if self.graphs.hybrid_decode_capturable {
            self.capture_sequence(|pipeline| pipeline.enqueue_decode_sequence())?
        } else {
            None
        };
        if acoustic.is_none() && decode.is_none() {
            return Ok(false);
        }
        let captured_count = u64::from(acoustic.is_some()) + u64::from(decode.is_some());

        if evict_lru(
            &mut self.graphs.hybrid_graph_cache,
            self.graphs.external_graph_cache_capacity,
            |entry| entry.last_used,
        ) {
            self.graphs.graph_evictions = self.graphs.graph_evictions.saturating_add(1);
        }
        self.graphs.hybrid_graph_cache.push(HybridGraphEntry {
            key: graph_key,
            acoustic,
            decode,
            last_used: self.graphs.external_graph_tick,
        });
        self.graphs.graph_captures = self.graphs.graph_captures.saturating_add(captured_count);
        let acoustic_cached = self
            .graphs
            .hybrid_graph_cache
            .last()
            .and_then(|entry| entry.acoustic.as_ref())
            .is_some();
        if acoustic_cached {
            self.graphs
                .hybrid_graph_cache
                .last()
                .and_then(|entry| entry.acoustic.as_ref())
                .expect("hybrid acoustic graph is present")
                .launch(&self.streams.main)?;
        } else {
            self.enqueue_acoustic_sequence(
                graph_key.streaming_f0,
                graph_key.pitch_frames,
                graph_key.f0_advance_frames,
                graph_key.rmvpe_samples,
                rmvpe_waveform,
            )?;
        }
        let decode_cached = self
            .graphs
            .hybrid_graph_cache
            .last()
            .and_then(|entry| entry.decode.as_ref())
            .is_some();
        if decode_cached {
            self.graphs
                .hybrid_graph_cache
                .last()
                .and_then(|entry| entry.decode.as_ref())
                .expect("hybrid decode graph is present")
                .launch(&self.streams.main)?;
        } else {
            self.enqueue_decode_sequence()?;
        }
        self.graphs.graph_replays = self
            .graphs
            .graph_replays
            .saturating_add(u64::from(acoustic_cached) + u64::from(decode_cached));
        Ok(true)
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
