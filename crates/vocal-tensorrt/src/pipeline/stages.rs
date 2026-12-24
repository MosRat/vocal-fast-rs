use super::{RMVPE_REALTIME_SAMPLES, RVC_F0_CACHE_FRAMES, RvcTrtPipeline};
use crate::{CudaStream, NativeBuildError};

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
        // Parallel acoustics are enabled only in native graph mode. Use GPU-side
        // event dependencies (`cudaStreamWaitEvent`) so the host thread never
        // stalls synchronizing streams mid-frame.
        let (hubert_stream, rmvpe_stream) = if self.streams.parallel_acoustic {
            self.stage_events
                .waveform_ready
                .record(&self.streams.main)?;
            self.streams
                .hubert
                .wait_event(&self.stage_events.waveform_ready)?;
            self.streams
                .rmvpe
                .wait_event(&self.stage_events.waveform_ready)?;
            (&self.streams.hubert, &self.streams.rmvpe)
        } else {
            (&self.streams.main, &self.streams.main)
        };
        self.stage_events.hubert_start.record(hubert_stream)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue hubert");
        }
        self.contexts
            .hubert
            .enqueue_named(hubert_stream, Some(c"rvc.hubert"))?;
        if self.retrieval.index.is_some() {
            self.stage_events.retrieval_start.record(hubert_stream)?;
        }
        self.enqueue_retrieval(hubert_stream)?;
        if self.retrieval.index.is_some() {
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
            let magnitude = self.bindings.rmvpe_magnitude.as_ref().ok_or_else(|| {
                NativeBuildError::Argument("missing external STFT magnitude buffer".into())
            })?;
            frontend.enqueue(
                rmvpe_waveform,
                rmvpe_samples * std::mem::size_of::<f32>(),
                magnitude,
                rmvpe_stream,
            )?;
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue rmvpe streaming={streaming_f0}");
        }
        if streaming_f0 && rmvpe_samples == RMVPE_REALTIME_SAMPLES {
            self.contexts
                .rmvpe_realtime
                .enqueue_named(rmvpe_stream, Some(c"rvc.rmvpe.realtime"))?;
        } else {
            self.contexts
                .rmvpe_full
                .enqueue_named(rmvpe_stream, Some(c"rvc.rmvpe.full"))?;
        }
        self.stage_events.rmvpe_end.record(rmvpe_stream)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: rmvpe enqueued");
        }
        if streaming_f0 {
            self.rolling_f0.append(
                &self.bindings.pitchf_raw,
                pitch_frames,
                advance_frames,
                rmvpe_stream,
            )?;
            if self.streams.parallel_acoustic {
                // Re-record `rmvpe_end` after `rolling_f0.append` so `main`
                // waits for the rolling F0 cache update before `pitch_matcher`.
                self.stage_events.rmvpe_end.record(rmvpe_stream)?;
            }
        }
        if self.streams.parallel_acoustic {
            self.streams
                .main
                .wait_event(&self.stage_events.hubert_end)?;
            self.streams.main.wait_event(&self.stage_events.rmvpe_end)?;
        }
        Ok(())
    }

    pub(super) fn enqueue_decode_sequence(&mut self) -> Result<(), NativeBuildError> {
        let trace = self.diagnostics.trace;
        self.stage_events
            .frontend_start
            .record(&self.streams.main)?;
        if self.active.streaming_pitch {
            self.pitch_matcher.enqueue_with_waveform(
                &self.rolling_f0.cache,
                RVC_F0_CACHE_FRAMES - self.active.pitch,
                self.active.pitch,
                true,
                Some((&self.input.waveform, self.active.waveform_samples)),
                &self.streams.main,
            )?;
        } else {
            self.pitch_matcher.enqueue_with_waveform(
                &self.bindings.pitchf_raw,
                0,
                self.active.pitch,
                false,
                None,
                &self.streams.main,
            )?;
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue frontend");
        }
        self.contexts
            .frontend
            .enqueue_named(&self.streams.main, Some(c"rvc.frontend"))?;
        self.enqueue_retrieval_protection()?;
        self.stage_events.frontend_end.record(&self.streams.main)?;
        self.stage_events.synth_start.record(&self.streams.main)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: enqueue synth");
        }
        self.contexts
            .synth
            .enqueue_named(&self.streams.main, Some(c"rvc.synth"))?;
        self.stage_events.synth_end.record(&self.streams.main)?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: all enqueued");
        }
        Ok(())
    }

    fn enqueue_retrieval(&self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        if let Some(index) = self.retrieval.index.as_ref() {
            if self.retrieval.protect_active()
                && let Some(protection) = &self.retrieval.protection
            {
                protection.save_raw(&self.input.hubert_features, self.active.hubert, stream)?;
            }
            index.blend(
                &self.input.hubert_features,
                self.active.hubert,
                &self.retrieval.ratio,
                stream,
            )?;
        }
        Ok(())
    }

    fn enqueue_retrieval_protection(&self) -> Result<(), NativeBuildError> {
        if self.retrieval.protect_active()
            && let Some(protection) = &self.retrieval.protection
        {
            protection.apply(
                &self.bindings.feats,
                &self.bindings.pitchf,
                &self.retrieval.ratio,
                self.active.rvc,
                self.active.hubert,
                &self.streams.main,
            )?;
        }
        Ok(())
    }
}
