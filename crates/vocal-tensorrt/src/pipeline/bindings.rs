use super::{
    PipelineShapeKey, RMVPE_REALTIME_SAMPLES, RvcTrtPipeline,
    profile::{RVC_HOP_SAMPLES, hubert_frames_for_samples, realtime_crop_for_profile},
};
use crate::NativeBuildError;

pub(super) struct PreparedWindow {
    pub(super) key: PipelineShapeKey,
    pub(super) rmvpe_waveform: *mut std::ffi::c_void,
    pub(super) same_shape: bool,
    pub(super) valid_synth_frames: usize,
    pub(super) upsample: usize,
    pub(super) realtime: bool,
}

impl RvcTrtPipeline {
    pub(super) fn prepare_window(
        &mut self,
        samples: usize,
        sid: i32,
        realtime_advance_frames: Option<usize>,
    ) -> Result<PreparedWindow, NativeBuildError> {
        let trace = self.diagnostics.trace;
        let realtime_mode = realtime_advance_frames.is_some();
        let streaming_f0 = realtime_mode && self.config.uses_f0;
        let advance_frames = realtime_advance_frames.unwrap_or(0);
        let rmvpe_realtime_interior = (RMVPE_REALTIME_SAMPLES / RVC_HOP_SAMPLES + 1)
            .saturating_sub(super::RVC_F0_LEFT_TRIM + super::RVC_F0_RIGHT_TRIM);
        let rmvpe_samples = if streaming_f0 {
            if !self.rolling_f0.initialized || advance_frames > rmvpe_realtime_interior {
                // Prime the device cache with a full RMVPE window, and also use
                // full-window RMVPE when `advance_frames` exceeds the 28-frame
                // short-window interior (e.g. voice_changer's 52-frame chunk on
                // 11,200 samples) so no cache positions stay stale.
                samples
            } else {
                if samples < RMVPE_REALTIME_SAMPLES {
                    return Err(NativeBuildError::Argument(format!(
                        "realtime waveform length {} is shorter than RMVPE context {}",
                        samples, RMVPE_REALTIME_SAMPLES
                    )));
                }
                RMVPE_REALTIME_SAMPLES
            }
        } else {
            samples
        };
        let rmvpe_waveform = self
            .input
            .waveform
            .device_ptr_offset((samples - rmvpe_samples) * std::mem::size_of::<f32>());
        let same_waveform = self.shapes.key.is_some_and(|key| key.samples == samples);
        let same_rmvpe = self.shapes.key.is_some_and(|key| {
            key.rmvpe_samples == rmvpe_samples && key.streaming_f0 == streaming_f0
        });
        let hubert_frames = self.bind_hubert(samples, same_waveform)?;
        let pitch_frames =
            self.bind_rmvpe(rmvpe_samples, streaming_f0, rmvpe_waveform, same_rmvpe)?;
        let p = &self.profile;
        let p_len_frames = samples / RVC_HOP_SAMPLES;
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
        self.active.rvc = rvc_frames;
        self.active.waveform_samples = samples;
        // A fixed realtime Synth plan is compiled with a static tail crop
        // (for 44960 this is 31 frames after skipping 250 context frames).
        // The graph therefore writes only that tail even when a caller uses
        // the legacy non-realtime `process()` entry point. Keep the same crop
        // metadata in both modes so the host never downloads unwritten bytes
        // from the reusable audio buffer. Broad profiles still decode the
        // complete context for non-realtime calls.
        let (synth_skip_head, synth_return_frames) =
            if realtime_mode || self.synthesis.synth_tail_mode {
                realtime_crop_for_profile(&self.profile, samples, rvc_frames)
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
        let same_shape = self.shapes.key.is_some_and(|key| {
            key.samples == samples
                && key.rmvpe_samples == rmvpe_samples
                && key.hubert_frames == hubert_frames
                && key.pitch_frames == pitch_frames
                && key.frontend_pitch_frames == frontend_pitch_frames
                && key.rvc_frames == rvc_frames
                && key.synth_frames == synth_frames
                && key.synth_skip_head == synth_skip_head
                && key.synth_return_frames == synth_return_frames
                && key.f0_advance_frames == advance_frames
                && key.protect_active == self.retrieval.protect_active()
                && key.streaming_f0 == streaming_f0
        });
        if !same_shape {
            self.contexts.frontend.set_input_shape(
                "hubert_features",
                &[1, hubert_frames as i64, self.config.feature_width as i64],
            )?;
            self.contexts
                .frontend
                .set_input_shape("pitchf_in", &[1, frontend_pitch_frames as i64])?;
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: frontend input shapes set");
        }
        for (name, buffer) in [
            ("hubert_features", &self.input.hubert_features),
            ("pitchf_in", &self.pitch_matcher.scaled),
            ("feats", &self.bindings.feats),
            ("pitch", &self.bindings.pitch),
            ("pitchf", &self.bindings.pitchf),
        ] {
            // SAFETY: pipeline-owned buffers cover the configured shapes and remain live through execution.
            unsafe {
                self.contexts
                    .frontend
                    .set_tensor_address_cached(name, buffer.device_ptr())?;
            }
        }
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: frontend addresses set");
        }
        // Estimate offline register from all RMVPE frames, including its
        // boundary frame, then let the frontend consume only the valid prefix.
        self.active.pitch = if streaming_f0 {
            rvc_frames
        } else {
            pitch_frames
        };
        self.active.streaming_pitch = streaming_f0;

        let up = self
            .config
            .upsample_rates
            .iter()
            .try_fold(1usize, |v, r| v.checked_mul(*r as usize))
            .ok_or_else(|| NativeBuildError::Argument("upsample product overflow".into()))?;
        if !same_shape {
            self.contexts.synth.set_input_shape(
                "feats",
                &[1, synth_frames as i64, self.config.feature_width as i64],
            )?;
            self.contexts.synth.set_input_shape("p_len", &[1])?;
            self.contexts.synth.set_input_shape("sid", &[1])?;
            if self.synthesis.synth_tail_controls {
                self.contexts.synth.set_input_shape("return_length", &[1])?;
            }
            self.contexts.synth.set_input_shape(
                "rnd",
                &[1, self.config.latent_channels as i64, synth_frames as i64],
            )?;
            if self.config.uses_f0 {
                self.contexts
                    .synth
                    .set_input_shape("pitch", &[1, synth_frames as i64])?;
                self.contexts
                    .synth
                    .set_input_shape("pitchf", &[1, synth_frames as i64])?;
                self.contexts
                    .synth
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
        if self.synthesis.last_p_len != Some(p_len_value) {
            self.input.control_host_ring.upload_bytes(
                &self.bindings.p_len,
                &p_len_value.to_le_bytes(),
                &self.streams.main,
            )?;
            self.synthesis.last_p_len = Some(p_len_value);
        }
        if self.synthesis.synth_tail_controls {
            let return_value = i32::try_from(synth_return_frames).map_err(|_| {
                NativeBuildError::Argument("Synth return length exceeds i32".into())
            })?;
            if self.synthesis.last_synth_return_length != Some(return_value) {
                self.input.control_host_ring.upload_bytes(
                    &self.synthesis.synth_return_length,
                    &return_value.to_le_bytes(),
                    &self.streams.main,
                )?;
                self.synthesis.last_synth_return_length = Some(return_value);
            }
        }
        if self.synthesis.last_sid != Some(sid) {
            self.input.control_host_ring.upload_bytes(
                &self.bindings.sid,
                &sid.to_le_bytes(),
                &self.streams.main,
            )?;
            self.synthesis.last_sid = Some(sid);
        }
        let frame_offset = 0usize;
        self.synthesis.upload_excitation(
            self.config.latent_channels as usize,
            synth_frames,
            up,
            self.config.uses_f0,
            if self.synthesis.synth_tail_mode && !self.debug_intermediates {
                synth_skip_head
            } else {
                0
            },
            &self.streams.main,
        )?;
        // SAFETY: pipeline-owned buffers cover the configured shapes and remain live through execution.
        unsafe {
            self.contexts.synth.set_tensor_address_cached(
                "feats",
                self.bindings.feats.device_ptr_offset(
                    frame_offset
                        .saturating_mul(self.config.feature_width as usize)
                        .saturating_mul(4),
                ),
            )?;
            self.contexts
                .synth
                .set_tensor_address_cached("p_len", self.bindings.p_len.device_ptr())?;
            self.contexts
                .synth
                .set_tensor_address_cached("sid", self.bindings.sid.device_ptr())?;
            if self.synthesis.synth_tail_controls {
                self.contexts.synth.set_tensor_address_cached(
                    "return_length",
                    self.synthesis.synth_return_length.device_ptr(),
                )?;
            }
            self.contexts
                .synth
                .set_tensor_address_cached("rnd", self.synthesis.rnd.device_ptr())?;
            self.contexts
                .synth
                .set_tensor_address_cached("audio", self.synthesis.audio.device_ptr())?;
            if self.config.uses_f0 {
                self.contexts.synth.set_tensor_address_cached(
                    "pitch",
                    self.bindings.pitch.device_ptr_offset(frame_offset * 4),
                )?;
                self.contexts.synth.set_tensor_address_cached(
                    "pitchf",
                    self.bindings.pitchf.device_ptr_offset(frame_offset * 4),
                )?;
                self.contexts.synth.set_tensor_address_cached(
                    "nsf_noise",
                    self.synthesis
                        .nsf_noise
                        .device_ptr_offset(frame_offset.saturating_mul(up) * 4),
                )?;
            }
        }
        let graph_key = PipelineShapeKey {
            samples,
            rmvpe_samples,
            hubert_frames,
            pitch_frames,
            frontend_pitch_frames,
            rvc_frames,
            synth_frames,
            synth_skip_head,
            synth_return_frames,
            f0_advance_frames: advance_frames,
            protect_active: self.retrieval.protect_active(),
            streaming_f0,
        };
        self.active.hubert = hubert_frames;
        Ok(PreparedWindow {
            key: graph_key,
            rmvpe_waveform,
            same_shape,
            valid_synth_frames,
            upsample: up,
            realtime: realtime_mode,
        })
    }

    fn bind_hubert(
        &mut self,
        samples: usize,
        same_waveform: bool,
    ) -> Result<usize, NativeBuildError> {
        let trace = self.diagnostics.trace;
        if !same_waveform {
            self.contexts
                .hubert
                .set_input_shape("waveform", &[1, samples as i64])?;
        }
        // SAFETY: pipeline-owned buffers cover the configured shapes and remain live through execution.
        unsafe {
            self.contexts
                .hubert
                .set_tensor_address_cached("waveform", self.input.waveform.device_ptr())?;
            self.contexts
                .hubert
                .set_tensor_address_cached("features", self.input.hubert_features.device_ptr())?;
        }
        let hubert_frames = if let Some((cached_samples, frames)) = self.shapes.hubert_frame_shape {
            if cached_samples == samples {
                frames
            } else {
                let hubert_shape = self.contexts.hubert.tensor_shape("features")?;
                let frames = concrete_dim(&hubert_shape, 1, hubert_frames_for_samples(samples))?;
                self.shapes.hubert_frame_shape = Some((samples, frames));
                frames
            }
        } else {
            let hubert_shape = self.contexts.hubert.tensor_shape("features")?;
            let frames = concrete_dim(&hubert_shape, 1, hubert_frames_for_samples(samples))?;
            self.shapes.hubert_frame_shape = Some((samples, frames));
            frames
        };
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: hubert frames={hubert_frames}");
        }
        Ok(hubert_frames)
    }

    fn bind_rmvpe(
        &mut self,
        rmvpe_samples: usize,
        streaming_f0: bool,
        rmvpe_waveform: *mut std::ffi::c_void,
        same_rmvpe: bool,
    ) -> Result<usize, NativeBuildError> {
        let trace = self.diagnostics.trace;
        let rmvpe = if streaming_f0 && rmvpe_samples == RMVPE_REALTIME_SAMPLES {
            &mut self.contexts.rmvpe_realtime
        } else {
            &mut self.contexts.rmvpe_full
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
                let magnitude = self.bindings.rmvpe_magnitude.as_ref().ok_or_else(|| {
                    NativeBuildError::Argument("missing external STFT magnitude buffer".into())
                })?;
                rmvpe.set_tensor_address_cached("stft_magnitude", magnitude.device_ptr())?;
            } else {
                rmvpe.set_tensor_address_cached("waveform", rmvpe_waveform)?;
            }
            rmvpe.set_tensor_address_cached("threshold", self.input.threshold.device_ptr())?;
            rmvpe.set_tensor_address_cached("pitchf", self.bindings.pitchf_raw.device_ptr())?;
        }
        if self.rmvpe_debug_outputs
            && let Some(debug_buffers) = &self.debug_buffers
        {
            unsafe {
                rmvpe
                    .set_tensor_address_cached("rmvpe_debug_mel", debug_buffers.mel.device_ptr())?;
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_bottleneck",
                    debug_buffers.bottleneck.device_ptr(),
                )?;
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_unet",
                    debug_buffers.unet.device_ptr(),
                )?;
                rmvpe
                    .set_tensor_address_cached("rmvpe_debug_gru", debug_buffers.gru.device_ptr())?;
                rmvpe.set_tensor_address_cached(
                    "rmvpe_debug_logits",
                    debug_buffers.logits.device_ptr(),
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
        let pitch_frames = if let Some((samples, streaming, frames)) = self.shapes.pitch_frame_shape
        {
            if samples == rmvpe_samples && streaming == streaming_f0 {
                frames
            } else {
                let pitch_shape = rmvpe.tensor_shape("pitchf")?;
                let frames = concrete_dim(&pitch_shape, 1, rmvpe_samples / 160 + 1)?;
                self.shapes.pitch_frame_shape = Some((rmvpe_samples, streaming_f0, frames));
                frames
            }
        } else {
            let pitch_shape = rmvpe.tensor_shape("pitchf")?;
            let frames = concrete_dim(&pitch_shape, 1, rmvpe_samples / 160 + 1)?;
            self.shapes.pitch_frame_shape = Some((rmvpe_samples, streaming_f0, frames));
            frames
        };
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: rmvpe frames={pitch_frames}");
        }
        Ok(pitch_frames)
    }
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
