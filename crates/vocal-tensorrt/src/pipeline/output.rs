use super::{
    PipelineShapeKey, RvcTrtOutput, RvcTrtPipeline, RvcTrtTimings, bindings::PreparedWindow,
};
use crate::{CudaBuffer, NativeBuildError};
use std::time::Instant;

impl RvcTrtPipeline {
    pub(super) fn download_output(
        &mut self,
        window: PreparedWindow,
        start: Instant,
        upload_ms: f64,
    ) -> Result<RvcTrtOutput, NativeBuildError> {
        let PreparedWindow {
            key: graph_key,
            same_shape,
            valid_synth_frames,
            upsample: up,
            realtime: realtime_mode,
            ..
        } = window;
        let PipelineShapeKey {
            synth_return_frames,
            synth_skip_head,
            synth_frames,
            hubert_frames,
            rvc_frames,
            pitch_frames,
            streaming_f0,
            ..
        } = graph_key;
        // Queue the final audio copy on the same stream before synchronizing.
        // Pageable cudaMemcpy after synchronization adds a second host-side
        // synchronization point on every callback.  A pinned ring keeps the
        // copy ordered with the graph while retaining an owned Vec API.
        // Static realtime plans emit only `synth_return_frames`; downloading
        // `synth_frames` here would include stale data from the previous
        // enqueue and is heard as broadband/mechanical noise by offline
        // callers that use `process()`.
        let audio_frames = if self.synthesis.synth_tail_mode {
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
            validate_audio_binding(&self.contexts.synth.tensor_shape("audio")?, audio_samples)?;
        }
        let async_audio_d2h = self.runtime_config.async_audio_d2h;
        let audio_host_slot = if self.debug_intermediates || !async_audio_d2h {
            None
        } else {
            Some(self.input.audio_host_ring.download_bytes_async(
                &self.synthesis.audio,
                audio_bytes_len,
                &self.streams.main,
            )?)
        };
        self.streams.main.synchronize()?;
        self.shapes.key = Some(graph_key);
        let hubert_enqueue_ms = self
            .stage_events
            .hubert_start
            .elapsed(&self.stage_events.hubert_end)?;
        let retrieval_enqueue_ms = if self.retrieval.index.is_some() {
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
        let mut audio = std::mem::take(&mut self.audio_workspace);
        audio.resize(audio_samples, 0.);
        if let Some(slot) = audio_host_slot {
            self.input.audio_host_ring.copy_f32(slot, &mut audio)?;
        } else {
            self.synthesis.audio.download_f32(&mut audio)?;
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
            let features = download(&self.input.hubert_features, hubert_frames * width)?;
            let rvc_features = download(&self.bindings.feats, rvc_frames * width)?;
            let raw_pitch = download(&self.bindings.pitchf_raw, pitch_frames.min(rvc_frames))?;
            let aligned_pitchf = download(&self.bindings.pitchf, rvc_frames)?;
            let mut pitch_bytes = vec![0_u8; rvc_frames * 4];
            self.bindings.pitch.download_bytes(&mut pitch_bytes)?;
            let coarse = pitch_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect();
            let (rmvpe_mel, rmvpe_bottleneck, rmvpe_unet, rmvpe_gru, rmvpe_logits) = if self
                .rmvpe_debug_outputs
                && let Some(debug_buffers) = &self.debug_buffers
            {
                let bottleneck_frames = pitch_frames.div_ceil(32);
                let padded_pitch_frames = bottleneck_frames * 32;
                let mel = download(&debug_buffers.mel, pitch_frames * 128)?;
                let bottleneck = download(&debug_buffers.bottleneck, 512 * bottleneck_frames * 4)?;
                let unet = download(&debug_buffers.unet, padded_pitch_frames * 16 * 128)?;
                let gru = download(&debug_buffers.gru, padded_pitch_frames * 512)?;
                let logits = download(&debug_buffers.logits, padded_pitch_frames * 360)?;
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
            self.rolling_f0.initialized = true;
        }
        Ok(RvcTrtOutput {
            audio,
            hubert_features,
            rvc_features,
            pitchf,
            aligned_pitchf,
            pitch,
            synth_random: if self.debug_intermediates {
                Some(self.synthesis.snapshot_last_rnd()?)
            } else {
                None
            },
            synth_noise: if self.debug_intermediates && self.config.uses_f0 {
                Some(self.synthesis.snapshot_last_noise()?)
            } else {
                None
            },
            valid_synth_frames,
            synth_skip_head: if self.synthesis.synth_tail_mode {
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
pub(super) fn validate_audio_binding(
    shape: &[i64],
    requested: usize,
) -> Result<(), NativeBuildError> {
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
