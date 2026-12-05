use super::{
    HybridGraphEntry, PipelineShapeKey, RMVPE_REALTIME_SAMPLES, RVC_F0_CACHE_FRAMES,
    RVC_F0_LEFT_TRIM, RVC_F0_RIGHT_TRIM, RvcTrtPipeline,
};
use crate::{CudaGraphExec, CudaStream, NativeBuildError};

impl RvcTrtPipeline {
    pub(super) fn enqueue_stage_sequence(
        &mut self,
        streaming_f0: bool,
        pitch_frames: usize,
        advance_frames: usize,
        rmvpe_samples: usize,
        rmvpe_waveform: *const std::ffi::c_void,
    ) -> Result<(), NativeBuildError> {
        self.enqueue_acoustic_sequence(
            streaming_f0,
            pitch_frames,
            advance_frames,
            rmvpe_samples,
            rmvpe_waveform,
        )?;
        self.enqueue_decode_sequence()
    }

    pub(super) fn enqueue_acoustic_sequence(
        &mut self,
        streaming_f0: bool,
        pitch_frames: usize,
        advance_frames: usize,
        rmvpe_samples: usize,
        rmvpe_waveform: *const std::ffi::c_void,
    ) -> Result<(), NativeBuildError> {
        let trace = self.diagnostics.trace;
        // Parallel acoustics are enabled only in native graph mode. Wait for the
        // owner stream to finish uploading before either acoustic stream reads it.
        let (hubert_stream, rmvpe_stream) = if self.parallel_acoustic {
            self.stream.synchronize()?;
            (&self.acoustic_hubert_stream, &self.acoustic_rmvpe_stream)
        } else {
            (&self.stream, &self.stream)
        };
        self.stage_events.hubert_start.record(hubert_stream)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue hubert");
        }
        self.hubert
            .enqueue_named(hubert_stream, Some("rvc.hubert"))?;
        if self.retrieval.is_some() {
            self.stage_events.retrieval_start.record(hubert_stream)?;
        }
        self.enqueue_retrieval(hubert_stream)?;
        if self.retrieval.is_some() {
            self.stage_events.retrieval_end.record(hubert_stream)?;
        }
        self.stage_events.hubert_end.record(hubert_stream)?;
        self.stage_events.rmvpe_start.record(rmvpe_stream)?;
        if self.rmvpe_external_stft {
            let frontend = self
                .cufft_frontends
                .iter_mut()
                .find(|(samples, _)| *samples == rmvpe_samples)
                .map(|(_, frontend)| frontend)
                .ok_or_else(|| {
                    NativeBuildError::Argument(format!(
                        "missing cuFFT frontend plan for {rmvpe_samples} samples"
                    ))
                })?;
            frontend.enqueue(
                rmvpe_waveform,
                rmvpe_samples * std::mem::size_of::<f32>(),
                &self.rmvpe_magnitude,
                rmvpe_stream,
            )?;
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue rmvpe streaming={streaming_f0}");
        }
        if streaming_f0 && rmvpe_samples == RMVPE_REALTIME_SAMPLES {
            self.rmvpe_realtime
                .enqueue_named(rmvpe_stream, Some("rvc.rmvpe.realtime"))?;
        } else {
            self.rmvpe_full
                .enqueue_named(rmvpe_stream, Some("rvc.rmvpe.full"))?;
        }
        self.stage_events.rmvpe_end.record(rmvpe_stream)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: rmvpe enqueued");
        }
        if streaming_f0 {
            let append_frames = pitch_frames
                .saturating_sub(RVC_F0_LEFT_TRIM + RVC_F0_RIGHT_TRIM)
                .min(RVC_F0_CACHE_FRAMES);
            if append_frames == 0 || advance_frames >= RVC_F0_CACHE_FRAMES {
                return Err(NativeBuildError::Argument(
                    "RMVPE streaming output/cache geometry is invalid".into(),
                ));
            }
            let retained = RVC_F0_CACHE_FRAMES - advance_frames;
            self.pitch_cache_scratch.device_copy_from(
                &self.pitch_cache,
                0,
                advance_frames * std::mem::size_of::<f32>(),
                retained * std::mem::size_of::<f32>(),
                rmvpe_stream,
            )?;
            self.pitch_cache_scratch.device_copy_from(
                &self.pitchf_raw,
                (RVC_F0_CACHE_FRAMES - append_frames) * std::mem::size_of::<f32>(),
                RVC_F0_LEFT_TRIM * std::mem::size_of::<f32>(),
                append_frames * std::mem::size_of::<f32>(),
                rmvpe_stream,
            )?;
            self.pitch_cache.device_copy_from(
                &self.pitch_cache_scratch,
                0,
                0,
                RVC_F0_CACHE_FRAMES * std::mem::size_of::<f32>(),
                rmvpe_stream,
            )?;
        }
        if self.parallel_acoustic {
            hubert_stream.synchronize()?;
            rmvpe_stream.synchronize()?;
        }
        Ok(())
    }

    pub(super) fn enqueue_decode_sequence(&mut self) -> Result<(), NativeBuildError> {
        let trace = self.diagnostics.trace;
        self.stage_events.frontend_start.record(&self.stream)?;
        if self.active_streaming_pitch {
            self.pitch_matcher.enqueue(
                &self.pitch_cache,
                RVC_F0_CACHE_FRAMES - self.active_pitch_frames,
                self.active_pitch_frames,
                true,
                &self.stream,
            )?;
        } else {
            self.pitch_matcher.enqueue(
                &self.pitchf_raw,
                0,
                self.active_pitch_frames,
                false,
                &self.stream,
            )?;
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue frontend");
        }
        self.frontend
            .enqueue_named(&self.stream, Some("rvc.frontend"))?;
        self.enqueue_retrieval_protection()?;
        self.stage_events.frontend_end.record(&self.stream)?;
        self.stage_events.synth_start.record(&self.stream)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue synth");
        }
        self.synth.enqueue_named(&self.stream, Some("rvc.synth"))?;
        self.stage_events.synth_end.record(&self.stream)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: all enqueued");
        }
        Ok(())
    }

    fn enqueue_retrieval(&self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        if let Some(index) = self.retrieval.as_ref() {
            if let Some(protection) = &self.retrieval_protection {
                protection.save_raw(&self.hubert_features, self.active_hubert_frames, stream)?;
            }
            index.blend(
                &self.hubert_features,
                self.active_hubert_frames,
                &self.retrieval_ratio,
                stream,
            )?;
        }
        Ok(())
    }

    fn enqueue_retrieval_protection(&self) -> Result<(), NativeBuildError> {
        if let Some(protection) = &self.retrieval_protection {
            protection.apply(
                &self.feats,
                &self.pitchf,
                &self.retrieval_ratio,
                self.active_rvc_frames,
                self.active_hubert_frames,
                &self.stream,
            )?;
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
        let capture_stream = self.stream.share_for_capture();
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
        let acoustic = if self.hybrid_acoustic_capturable {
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
        let decode = if self.hybrid_decode_capturable {
            self.capture_sequence(|pipeline| pipeline.enqueue_decode_sequence())?
        } else {
            None
        };
        if acoustic.is_none() && decode.is_none() {
            return Ok(false);
        }
        let captured_count = u64::from(acoustic.is_some()) + u64::from(decode.is_some());

        if super::evict_lru(
            &mut self.hybrid_graph_cache,
            self.external_graph_cache_capacity,
            |entry| entry.last_used,
        ) {
            self.graph_evictions = self.graph_evictions.saturating_add(1);
        }
        self.hybrid_graph_cache.push(HybridGraphEntry {
            key: graph_key,
            acoustic,
            decode,
            last_used: self.external_graph_tick,
        });
        self.graph_captures = self.graph_captures.saturating_add(captured_count);
        let acoustic_cached = self
            .hybrid_graph_cache
            .last()
            .and_then(|entry| entry.acoustic.as_ref())
            .is_some();
        if acoustic_cached {
            self.hybrid_graph_cache
                .last()
                .and_then(|entry| entry.acoustic.as_ref())
                .expect("hybrid acoustic graph is present")
                .launch(&self.stream)?;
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
            .hybrid_graph_cache
            .last()
            .and_then(|entry| entry.decode.as_ref())
            .is_some();
        if decode_cached {
            self.hybrid_graph_cache
                .last()
                .and_then(|entry| entry.decode.as_ref())
                .expect("hybrid decode graph is present")
                .launch(&self.stream)?;
        } else {
            self.enqueue_decode_sequence()?;
        }
        self.graph_replays = self
            .graph_replays
            .saturating_add(u64::from(acoustic_cached) + u64::from(decode_cached));
        Ok(true)
    }
}
