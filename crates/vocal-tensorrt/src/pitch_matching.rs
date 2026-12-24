//! Stable device controls keep matching compatible with captured CUDA graphs.
use crate::{CudaBuffer, CudaStream, NativeBuildError, PinnedHostRing, ffi};
use std::ptr;
use vocal_types::{AutoPitchConfig, pitch_calibration_frames};

pub(crate) struct DevicePitchMatcher {
    pub scaled: CudaBuffer,
    scratch: CudaBuffer,
    controls: CudaBuffer,
    controls_host_ring: PinnedHostRing,
    state: CudaBuffer,
    last: (f32, AutoPitchConfig),
    fresh_samples: usize,
    skip_samples: usize,
    last_min_frame: usize,
}

impl DevicePitchMatcher {
    pub fn new(max_frames: usize, stream: &CudaStream) -> Result<Self, NativeBuildError> {
        let bytes = max_frames
            .checked_mul(4)
            .filter(|&n| n > 0)
            .ok_or_else(|| NativeBuildError::Argument("pitch buffer capacity overflow".into()))?;
        let controls = CudaBuffer::new(16)?;
        let mut controls_host_ring = PinnedHostRing::new(3, 16)?;
        // Low-level pipeline diagnostics preserve raw F0 by default. Engine
        // adapters explicitly install the shared, enabled-by-default policy.
        let policy = AutoPitchConfig::disabled();
        controls_host_ring.upload_f32(&controls, &[0., policy.target_hz, 0., 0.], stream)?;
        let state = CudaBuffer::new(8)?;
        state.zero_async(stream)?;
        Ok(Self {
            scaled: CudaBuffer::new(bytes)?,
            scratch: CudaBuffer::new(bytes)?,
            controls,
            controls_host_ring,
            state,
            last: (0., policy),
            fresh_samples: usize::MAX,
            skip_samples: 0,
            last_min_frame: 0,
        })
    }

    fn upload_controls(&mut self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        let (manual, policy) = self.last;
        self.controls_host_ring.upload_f32(
            &self.controls,
            &[
                f32::from(policy.enabled),
                policy.target_hz,
                manual,
                self.last_min_frame as f32,
            ],
            stream,
        )
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), NativeBuildError> {
        self.fresh_samples = usize::MAX;
        self.skip_samples = 0;
        if self.last_min_frame != 0 {
            self.last_min_frame = 0;
            self.upload_controls(stream)?;
        }
        self.state.zero_async(stream)
    }

    /// Unlock pitch matching and exclude pre-request speech still in the
    /// rolling waveform window (plus `pending_samples_16k` already buffered by
    /// the caller) until fully post-request frames arrive.
    pub fn recalibrate(
        &mut self,
        pending_samples_16k: usize,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        self.fresh_samples = 0;
        self.skip_samples = pending_samples_16k;
        self.state.zero_async(stream)
    }

    /// Advance the post-recalibration fresh-sample counter by the exact 16 kHz
    /// streaming chunk size so every eligible calibration frame contains 100%
    /// post-request samples (independent of RMVPE's rounded frame advance).
    pub fn advance_calibration_window(
        &mut self,
        advance_samples_16k: usize,
        window_samples_16k: usize,
        total_frames: usize,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        let skipped = advance_samples_16k.min(self.skip_samples);
        self.skip_samples -= skipped;
        let fresh_advance = advance_samples_16k - skipped;
        let min_frame = if self.fresh_samples < usize::MAX {
            self.fresh_samples = self.fresh_samples.saturating_add(fresh_advance);
            if self.fresh_samples >= window_samples_16k {
                self.fresh_samples = usize::MAX;
                0
            } else {
                let stale_samples = window_samples_16k.saturating_sub(self.fresh_samples);
                stale_samples
                    .div_ceil(vocal_types::PITCH_CALIBRATION_FRAME_SAMPLES)
                    .min(total_frames)
            }
        } else {
            0
        };
        if min_frame != self.last_min_frame {
            self.last_min_frame = min_frame;
            self.upload_controls(stream)?;
        }
        Ok(())
    }

    pub fn set(
        &mut self,
        manual: f32,
        policy: AutoPitchConfig,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        policy
            .validate()
            .map_err(|e| NativeBuildError::Argument(e.to_string()))?;
        if !manual.is_finite() || !(-96.0..=96.0).contains(&manual) {
            return Err(NativeBuildError::Argument(
                "manual pitch must be finite and in [-96,96]".into(),
            ));
        }
        if self.last != (manual, policy) {
            let policy_changed = self.last.1 != policy;
            self.last = (manual, policy);
            if policy_changed {
                // Unlock pitch matching while preserving any active
                // post-recalibration fresh-frame exclusion boundary.
                self.state.zero_async(stream)?;
            }
            self.upload_controls(stream)?;
        }
        Ok(())
    }
    #[cfg(test)]
    pub fn enqueue(
        &self,
        raw: &CudaBuffer,
        offset_frames: usize,
        frames: usize,
        streaming: bool,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        self.enqueue_with_waveform(raw, offset_frames, frames, streaming, None, stream)
    }

    pub fn enqueue_with_waveform(
        &self,
        raw: &CudaBuffer,
        offset_frames: usize,
        frames: usize,
        streaming: bool,
        waveform: Option<(&CudaBuffer, usize)>,
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        if frames == 0
            || frames > i32::MAX as usize
            || frames > self.scaled.bytes / 4
            || offset_frames
                .checked_add(frames)
                .is_none_or(|n| n > raw.bytes / 4)
        {
            return Err(NativeBuildError::Argument(
                "invalid pitch matching buffer geometry".into(),
            ));
        }
        let (waveform_ptr, waveform_samples) = match waveform {
            Some((buf, samples)) => {
                if samples > i32::MAX as usize || samples > buf.bytes / 4 {
                    return Err(NativeBuildError::Argument(
                        "invalid pitch calibration waveform geometry".into(),
                    ));
                }
                (buf.device_ptr().cast::<f32>().cast_const(), samples as i32)
            }
            None => (ptr::null(), 0),
        };
        let mut error = ptr::null_mut();
        let code = unsafe {
            ffi::vocal_pitch_match(
                raw.device_ptr_offset(offset_frames * 4).cast(),
                self.scaled.device_ptr().cast(),
                self.controls.device_ptr().cast(),
                self.state.device_ptr().cast(),
                self.scratch.device_ptr().cast(),
                frames as i32,
                if streaming {
                    pitch_calibration_frames(frames) as i32
                } else {
                    2
                },
                i32::from(streaming),
                waveform_ptr,
                waveform_samples,
                stream.native_handle(),
                &mut error,
            )
        };
        if code != 0 {
            return Err(NativeBuildError::Api(ffi::native_message(
                error,
                "pitch matching failed",
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vocal_types::PitchMatcher;

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn masked_prefix_cannot_outvote_fifty_fresh_frames() {
        let stream = CudaStream::new().unwrap();
        let mut matcher = DevicePitchMatcher::new(281, &stream).unwrap();
        let raw = CudaBuffer::new(281 * 4).unwrap();
        let mut values = [220.; 281];
        values[231] = 110.;
        raw.upload_f32(&values).unwrap();
        matcher
            .set(
                0.,
                AutoPitchConfig {
                    enabled: true,
                    target_hz: 220.,
                },
                &stream,
            )
            .unwrap();
        matcher.recalibrate(0, &stream).unwrap();
        matcher
            .advance_calibration_window(50 * 160, 281 * 160, 281, &stream)
            .unwrap();
        matcher.enqueue(&raw, 0, 281, true, &stream).unwrap();
        stream.synchronize().unwrap();
        let mut state = [0.; 2];
        matcher.state.download_f32(&mut state).unwrap();
        assert_eq!(state, [1., 0.]);
    }
    #[test]
    #[ignore = "requires CUDA GPU"]
    fn graph_replay_tracks_controls_without_modifying_raw_or_repeating_shift() {
        let stream = CudaStream::new().unwrap();
        for n in [6, 7, 281, 282, 2201, 8193] {
            let mut matcher = DevicePitchMatcher::new(n, &stream).unwrap();
            let raw = CudaBuffer::new(n * 4).unwrap();
            raw.upload_f32(&vec![0.; n]).unwrap();
            matcher
                .set(0., AutoPitchConfig::default(), &stream)
                .unwrap();
            let capture = stream.begin_capture().unwrap();
            matcher.enqueue(&raw, 0, n, true, &stream).unwrap();
            let graph = capture.finish().unwrap();
            let mut cpu = PitchMatcher::default();
            for (freq, manual, policy) in [
                (0., 0., AutoPitchConfig::default()),
                (140., 0., AutoPitchConfig::default()),
                (280., 2., AutoPitchConfig::default()),
                (140., 0., AutoPitchConfig::disabled()),
                (
                    140.,
                    -2.,
                    AutoPitchConfig {
                        target_hz: 155.,
                        ..Default::default()
                    },
                ),
            ] {
                let mut values = vec![freq; n];
                values[0] = 0.;
                values[n / 2] = 0.;
                values[n - 1] = 0.;
                raw.upload_f32(&values).unwrap();
                matcher.set(manual, policy, &stream).unwrap();
                graph.launch(&stream).unwrap();
                stream.synchronize().unwrap();
                let expected = cpu.resolve(&values, policy, manual, true);
                let mut actual = vec![0.; n];
                matcher.scaled.download_f32(&mut actual).unwrap();
                for (&a, &b) in actual.iter().zip(&values) {
                    assert!(
                        (a - b * 2f32.powf(expected / 12.)).abs() < 0.001,
                        "n={n} {a} {expected}"
                    );
                }
                raw.download_f32(&mut actual).unwrap();
                assert_eq!(actual, values);
            }
            matcher.reset(&stream).unwrap();
            cpu.reset();
            matcher
                .set(0., AutoPitchConfig::default(), &stream)
                .unwrap();
            let values = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        0.
                    } else {
                        100. + (i % 100) as f32 * 2.
                    }
                })
                .collect::<Vec<_>>();
            raw.upload_f32(&values).unwrap();
            matcher.enqueue(&raw, 0, n, false, &stream).unwrap();
            stream.synchronize().unwrap();
            let mut actual = vec![0.; n];
            matcher.scaled.download_f32(&mut actual).unwrap();
            let expected = cpu.resolve(&values, AutoPitchConfig::default(), 0., false);
            for (&a, &b) in actual.iter().zip(&values) {
                assert!(
                    (a - b * 2f32.powf(expected / 12.)).abs() < 0.001,
                    "offline n={n}"
                );
            }
            if n == 281 {
                let begin = crate::timing::CudaEvent::new().unwrap();
                let end = crate::timing::CudaEvent::new().unwrap();
                matcher.reset(&stream).unwrap();
                begin.record(&stream).unwrap();
                matcher.enqueue(&raw, 0, n, true, &stream).unwrap();
                end.record(&stream).unwrap();
                stream.synchronize().unwrap();
                let calibration_ms = begin.elapsed(&end).unwrap();
                begin.record(&stream).unwrap();
                for _ in 0..100 {
                    graph.launch(&stream).unwrap();
                }
                end.record(&stream).unwrap();
                stream.synchronize().unwrap();
                eprintln!(
                    "CUDA matcher n={n}: calibration_ms={calibration_ms}, locked_replay_ms={}",
                    begin.elapsed(&end).unwrap() / 100.
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn cuda_calibration_mask_matches_cpu_and_ignores_hiss_until_speech_arrives() {
        let stream = CudaStream::new().unwrap();
        let frames = 281_usize;
        let samples = frames * 160;
        let mut matcher = DevicePitchMatcher::new(frames, &stream).unwrap();
        matcher
            .set(0., AutoPitchConfig::default(), &stream)
            .unwrap();
        let raw_buf = CudaBuffer::new(frames * 4).unwrap();
        let wave_buf = CudaBuffer::new(samples * 4).unwrap();

        let sine = |freq: f32, amp: f32| -> Vec<f32> {
            (0..160)
                .map(|i| (std::f32::consts::TAU * freq * i as f32 / 16_000.0).sin() * amp)
                .collect()
        };
        let mut wave = vec![0.0_f32; samples];
        let mut raw = vec![0.0_f32; frames];
        for f in 0..120 {
            wave[f * 160..(f + 1) * 160].copy_from_slice(&sine(4_500.0, 0.05));
            raw[f] = 400.0;
        }
        wave_buf.upload_f32(&wave).unwrap();
        raw_buf.upload_f32(&raw).unwrap();
        matcher
            .enqueue_with_waveform(
                &raw_buf,
                0,
                frames,
                true,
                Some((&wave_buf, samples)),
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let mut actual = vec![0.0_f32; frames];
        matcher.scaled.download_f32(&mut actual).unwrap();
        // Still unlocked: hiss frames did not lock, so output matches unshifted raw F0.
        assert!((actual[10] - 400.0).abs() < 1e-3);

        // Now add 80 frames of clean 140 Hz speech: CUDA must lock to +10 st (same as CPU).
        for f in 120..200 {
            wave[f * 160..(f + 1) * 160].copy_from_slice(&sine(140.0, 0.08));
            raw[f] = 140.0;
        }
        wave_buf.upload_f32(&wave).unwrap();
        raw_buf.upload_f32(&raw).unwrap();
        matcher
            .enqueue_with_waveform(
                &raw_buf,
                0,
                frames,
                true,
                Some((&wave_buf, samples)),
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        matcher.scaled.download_f32(&mut actual).unwrap();
        let mut mask = Vec::new();
        vocal_types::compute_pitch_calibration_mask_into(&wave, frames, &mut mask);
        let mut cpu = PitchMatcher::default();
        let expected_st = cpu.resolve_masked(&raw, &mask, AutoPitchConfig::default(), 0.0, true);
        assert_eq!(expected_st, 10.0);
        let expected_factor = 2.0_f32.powf(expected_st / 12.0);
        for (&a, &b) in actual.iter().zip(&raw) {
            assert!((a - b * expected_factor).abs() < 1e-3);
        }

        // Recalibrate (excluding pre-request 140 Hz speech still in the rolling
        // window): a silent batch — even after changing auto_pitch target_hz —
        // must NOT relock to the old 140 Hz speech!
        matcher.recalibrate(0, &stream).unwrap();
        for f in 0..256 {
            wave[f * 160..(f + 1) * 160].copy_from_slice(&sine(140.0, 0.08));
            raw[f] = 140.0;
        }
        for f in 256..frames {
            wave[f * 160..(f + 1) * 160].fill(0.0);
            raw[f] = 0.0;
        }
        wave_buf.upload_f32(&wave).unwrap();
        raw_buf.upload_f32(&raw).unwrap();
        matcher
            .advance_calibration_window(4_000, samples, frames, &stream)
            .unwrap();
        // Changing auto-pitch target while recalibration is pending must preserve
        // the fresh-frame exclusion boundary.
        matcher
            .set(
                0.,
                AutoPitchConfig {
                    enabled: true,
                    target_hz: 260.0,
                },
                &stream,
            )
            .unwrap();
        matcher
            .enqueue_with_waveform(
                &raw_buf,
                0,
                frames,
                true,
                Some((&wave_buf, samples)),
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        matcher.scaled.download_f32(&mut actual).unwrap();
        assert!(
            (actual[100] - 140.0).abs() < 1e-3,
            "recalibrate + policy tweak must not relock on pre-request speech (got {})",
            actual[100]
        );
        matcher
            .set(0., AutoPitchConfig::default(), &stream)
            .unwrap();

        // Now deliver 50 fresh frames of 280 Hz speech across two 25-frame advances.
        for f in 206..frames {
            wave[f * 160..(f + 1) * 160].copy_from_slice(&sine(280.0, 0.08));
            raw[f] = 280.0;
        }
        wave_buf.upload_f32(&wave).unwrap();
        raw_buf.upload_f32(&raw).unwrap();
        matcher
            .advance_calibration_window(8_000, samples, frames, &stream)
            .unwrap();
        matcher
            .enqueue_with_waveform(
                &raw_buf,
                0,
                frames,
                true,
                Some((&wave_buf, samples)),
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        matcher.scaled.download_f32(&mut actual).unwrap();
        let recal_factor = 2.0_f32.powf(-2.0 / 12.0);
        assert!((actual[220] - 280.0 * recal_factor).abs() < 1e-3);

        // Bit-for-bit IEEE-754 non-FMA boundary parity with Rust CPU check.
        let mut boundary_frame = vec![0.0_f32; 160];
        boundary_frame[..80].fill(0.0002_f32);
        boundary_frame[80..].fill(-0.0070682378_f32);
        assert!(!vocal_types::pitch_calibration_frame_eligible(
            &boundary_frame
        ));
        matcher.reset(&stream).unwrap();
        for f in 0..frames {
            wave[f * 160..(f + 1) * 160].copy_from_slice(&boundary_frame);
            raw[f] = 140.0;
        }
        wave_buf.upload_f32(&wave).unwrap();
        raw_buf.upload_f32(&raw).unwrap();
        matcher
            .enqueue_with_waveform(
                &raw_buf,
                0,
                frames,
                true,
                Some((&wave_buf, samples)),
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        matcher.scaled.download_f32(&mut actual).unwrap();
        assert!(
            (actual[10] - 140.0).abs() < 1e-3,
            "CUDA energy accumulation must match Rust IEEE-754 non-FMA rejection"
        );

        // Non-integral voice_changer counterexample: window = 11,200 (70 frames,
        // calibration minimum = 35), chunk = 8,192 samples, pending = 2,720 pre-request
        // samples -> only 5,472 post-request samples -> 34 fully post-request frames
        // (frame 35 contains 128 pre-request samples!) -> MUST NOT prematurely lock!
        let vc_frames = 70_usize;
        let vc_samples = 11_200_usize;
        let mut vc_matcher = DevicePitchMatcher::new(vc_frames, &stream).unwrap();
        vc_matcher
            .set(0., AutoPitchConfig::default(), &stream)
            .unwrap();
        let vc_raw_buf = CudaBuffer::new(vc_frames * 4).unwrap();
        let vc_wave_buf = CudaBuffer::new(vc_samples * 4).unwrap();
        let mut vc_wave = vec![0.0_f32; vc_samples];
        for f in 0..vc_frames {
            vc_wave[f * 160..(f + 1) * 160].copy_from_slice(&sine(140.0, 0.08));
        }
        let vc_raw = vec![140.0_f32; vc_frames];
        vc_wave_buf.upload_f32(&vc_wave).unwrap();
        vc_raw_buf.upload_f32(&vc_raw).unwrap();
        vc_matcher.recalibrate(2_720, &stream).unwrap();
        vc_matcher
            .advance_calibration_window(8_192, vc_samples, vc_frames, &stream)
            .unwrap();
        vc_matcher
            .enqueue_with_waveform(
                &vc_raw_buf,
                0,
                vc_frames,
                true,
                Some((&vc_wave_buf, vc_samples)),
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let mut vc_actual = vec![0.0_f32; vc_frames];
        vc_matcher.scaled.download_f32(&mut vc_actual).unwrap();
        assert!(
            (vc_actual[60] - 140.0).abs() < 1e-3,
            "34 fully post-request frames must stay below 35-frame threshold (got {})",
            vc_actual[60]
        );
    }
}
