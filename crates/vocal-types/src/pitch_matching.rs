//! Register matching shared by CPU execution and GPU parity checks.
use crate::AutoPitchConfig;

/// Hop size in samples for one 10 ms pitch frame at 16 kHz.
pub const PITCH_CALIBRATION_FRAME_SAMPLES: usize = 160;
/// Minimum 10 ms frame RMS (~-46 dBFS) required for a voiced frame to count
/// toward streaming automatic pitch calibration. Conservative enough to keep
/// soft speech while rejecting room rumble and faint breaths.
pub const PITCH_CALIBRATION_MIN_RMS: f32 = 0.005;
/// Maximum 10 ms frame zero-crossing rate allowed for a voiced frame to count
/// toward streaming automatic pitch calibration. Keeps speech and singing up to
/// 1,200 Hz + formants while rejecting broadband breath hiss and throat clears.
pub const PITCH_CALIBRATION_MAX_ZCR: f32 = 0.30;

/// Require 500 ms of voiced evidence in a normal realtime context. Short
/// profiles use half their context; silence never locks the calibration.
pub fn pitch_calibration_frames(frames: usize) -> usize {
    (frames / 2).clamp(2, 50)
}

/// Returns true when a 16 kHz frame has enough energy and low enough
/// zero-crossing noise to represent clean speech for pitch-register calibration.
/// Must stay bit-for-bit aligned with `frame_eligible_for_calibration` in
/// `crates/vocal-tensorrt/native/pitch_matching.cu`.
pub fn pitch_calibration_frame_eligible(frame_16k: &[f32]) -> bool {
    let len = frame_16k.len();
    if len < 2 {
        return false;
    }
    let first = frame_16k[0];
    if !first.is_finite() {
        return false;
    }
    let mut energy = first * first;
    let mut crossings = 0_u32;
    let mut prev_nonneg = first >= 0.0;
    for &sample in &frame_16k[1..] {
        if !sample.is_finite() {
            return false;
        }
        energy += sample * sample;
        let cur_nonneg = sample >= 0.0;
        if cur_nonneg != prev_nonneg {
            crossings += 1;
        }
        prev_nonneg = cur_nonneg;
    }
    let mean_sq = energy / len as f32;
    let zcr = crossings as f32 / (len - 1) as f32;
    mean_sq >= PITCH_CALIBRATION_MIN_RMS * PITCH_CALIBRATION_MIN_RMS
        && zcr <= PITCH_CALIBRATION_MAX_ZCR
}

/// Fill `out` with `frames` per-frame calibration eligibility weights (`1.0`
/// for clean speech frames, `0.0` for quiet breath/hiss/noise frames), reusing
/// `out`'s allocation.
pub fn compute_pitch_calibration_mask_into(
    waveform_16k: &[f32],
    frames: usize,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.reserve(frames);
    for frame in 0..frames {
        let start = frame.saturating_mul(PITCH_CALIBRATION_FRAME_SAMPLES);
        let eligible = if start >= waveform_16k.len() {
            false
        } else {
            let end = start
                .saturating_add(PITCH_CALIBRATION_FRAME_SAMPLES)
                .min(waveform_16k.len());
            pitch_calibration_frame_eligible(&waveform_16k[start..end])
        };
        out.push(if eligible { 1.0 } else { 0.0 });
    }
}

/// Applio's median of the linearly interpolated F0 contour. The workspace is
/// retained by its owner; selection is linear time and does not sort all F0.
pub fn estimate_pitch_offset(raw: &[f32], target_hz: f32, scratch: &mut Vec<f32>) -> Option<f32> {
    estimate_pitch_offset_inner(raw, None, target_hz, scratch)
}

/// Variant of [`estimate_pitch_offset`] that ignores frames where `eligible[i] <= 0.0`
/// during calibration without mutating the underlying F0 contour.
pub fn estimate_pitch_offset_masked(
    raw: &[f32],
    eligible: &[f32],
    target_hz: f32,
    scratch: &mut Vec<f32>,
) -> Option<f32> {
    estimate_pitch_offset_inner(raw, Some(eligible), target_hz, scratch)
}

fn estimate_pitch_offset_inner(
    raw: &[f32],
    eligible: Option<&[f32]>,
    target_hz: f32,
    scratch: &mut Vec<f32>,
) -> Option<f32> {
    if !target_hz.is_finite() || target_hz <= 0.0 {
        return None;
    }
    let valid = |i: usize| {
        let x = raw[i];
        let mask_ok = eligible.is_none_or(|m| m.get(i).copied().unwrap_or(0.0) > 0.0);
        mask_ok && x.is_finite() && x > 0.0
    };
    let first = (0..raw.len()).find(|&i| valid(i))?;
    let second = (first + 1..raw.len()).find(|&i| valid(i))?;
    scratch.clear();
    scratch.resize(raw.len(), raw[first]);
    let mut left = first;
    for right in (second..raw.len()).filter(|&i| valid(i)) {
        let step = (raw[right] - raw[left]) / (right - left) as f32;
        for (i, value) in scratch[left..right].iter_mut().enumerate() {
            *value = raw[left] + step * i as f32;
        }
        left = right;
    }
    scratch[left..].fill(raw[left]);
    let mid = scratch.len() / 2;
    let (lower, value, _) = scratch.select_nth_unstable_by(mid, f32::total_cmp);
    let median = if raw.len().is_multiple_of(2) {
        (*value
            + lower
                .iter()
                .copied()
                .max_by(f32::total_cmp)
                .unwrap_or(*value))
            * 0.5
    } else {
        *value
    };
    Some(
        (12.0 * (target_hz / median).log2())
            .round_ties_even()
            .clamp(-12.0, 12.0),
    )
}

#[derive(Default)]
pub struct PitchMatcher {
    scratch: Vec<f32>,
    config: Option<AutoPitchConfig>,
    offset: Option<f32>,
}
impl PitchMatcher {
    pub fn reset(&mut self) {
        self.offset = None;
    }
    pub fn offset(&self) -> Option<f32> {
        self.offset
    }
    pub fn resolve(
        &mut self,
        raw: &[f32],
        config: AutoPitchConfig,
        manual: f32,
        streaming: bool,
    ) -> f32 {
        self.resolve_inner(raw, None, config, manual, streaming)
    }

    /// Resolve effective pitch shift while restricting calibration evidence to
    /// frames marked eligible (`eligible[i] > 0.0`).
    pub fn resolve_masked(
        &mut self,
        raw: &[f32],
        eligible: &[f32],
        config: AutoPitchConfig,
        manual: f32,
        streaming: bool,
    ) -> f32 {
        self.resolve_inner(raw, Some(eligible), config, manual, streaming)
    }

    fn resolve_inner(
        &mut self,
        raw: &[f32],
        eligible: Option<&[f32]>,
        config: AutoPitchConfig,
        manual: f32,
        streaming: bool,
    ) -> f32 {
        if self.config != Some(config) {
            self.reset();
            self.config = Some(config);
        }
        if !config.enabled {
            return manual;
        }
        if !streaming || self.offset.is_none() {
            if !streaming {
                self.offset = None;
            }
            let voiced = (0..raw.len())
                .filter(|&i| {
                    let x = raw[i];
                    let mask_ok = eligible.is_none_or(|m| m.get(i).copied().unwrap_or(0.0) > 0.0);
                    mask_ok && x.is_finite() && x > 0.0
                })
                .count();
            let minimum = if streaming {
                pitch_calibration_frames(raw.len())
            } else {
                2
            };
            if voiced >= minimum {
                self.offset =
                    estimate_pitch_offset_inner(raw, eligible, config.target_hz, &mut self.scratch);
            }
        }
        manual + self.offset.unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interpolation_and_median_match_reference_and_do_not_change_raw() {
        let mut scratch = vec![];
        let raw = [0., 100., 0., 0., 200., 0.];
        assert_eq!(estimate_pitch_offset(&raw, 300., &mut scratch), Some(12.));
        assert_eq!(raw, [0., 100., 0., 0., 200., 0.]);
        assert_eq!(
            estimate_pitch_offset(&[0., 120., 0.], 255., &mut scratch),
            None
        );
        assert_eq!(estimate_pitch_offset(&[0.; 10], 255., &mut scratch), None);
        assert_eq!(
            estimate_pitch_offset(&[140.; 281], 255., &mut scratch),
            Some(10.)
        );
    }
    #[test]
    fn calibration_survives_silence_and_freezes_until_reset_or_policy_change() {
        let mut matcher = PitchMatcher::default();
        let config = AutoPitchConfig::default();
        assert_eq!(matcher.resolve(&[0.; 281], config, 0., true), 0.);
        assert_eq!(matcher.offset(), None);
        assert_eq!(matcher.resolve(&[140.; 281], config, 0., true), 10.);
        assert_eq!(matcher.resolve(&[280.; 281], config, 2., true), 12.);
        assert_eq!(matcher.resolve(&[0.; 281], config, 0., true), 10.);
        matcher.reset();
        assert_eq!(matcher.resolve(&[280.; 281], config, 0., true), -2.);
        assert_eq!(
            matcher.resolve(
                &[140.; 281],
                AutoPitchConfig {
                    target_hz: 155.,
                    ..config
                },
                0.,
                true
            ),
            2.
        );
        assert_eq!(
            matcher.resolve(&[140.; 281], AutoPitchConfig::disabled(), 3., true),
            3.
        );
    }
    #[test]
    fn old_configuration_enables_matching_and_invalid_targets_fail() {
        let config: crate::ConversionConfig = serde_json::from_str(
            r#"{"pitchSemitones":0,"indexRatio":0,"protect":0.33,"rmsMixRate":1}"#,
        )
        .unwrap();
        assert!(config.auto_pitch.enabled);
        let disabled: crate::ConversionConfig =
            serde_json::from_str(r#"{"autoPitch":{"enabled":false}}"#).unwrap();
        assert!(!disabled.auto_pitch.enabled);
        assert_eq!(disabled.auto_pitch.target_hz, 255.);
        for target_hz in [0., 49., 1201., f32::NAN] {
            assert!(
                AutoPitchConfig {
                    target_hz,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
    }

    #[test]
    fn offline_silence_does_not_reuse_a_previous_segment_offset() {
        let mut matcher = PitchMatcher::default();
        assert_eq!(
            matcher.resolve(&[140.; 281], AutoPitchConfig::default(), 0., false),
            10.
        );
        assert_eq!(
            matcher.resolve(&[0.; 281], AutoPitchConfig::default(), 2., false),
            2.
        );
        assert_eq!(matcher.offset(), None);
    }

    #[test]
    fn calibration_mask_filters_breath_and_hiss_while_keeping_speech_and_soprano() {
        let sine = |freq_hz: f32, amp: f32, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (std::f32::consts::TAU * freq_hz * i as f32 / 16_000.0).sin() * amp)
                .collect()
        };
        // Normal voiced speech (140 Hz) and high soprano (1,000 Hz) are eligible.
        assert!(pitch_calibration_frame_eligible(&sine(140.0, 0.08, 160)));
        assert!(pitch_calibration_frame_eligible(&sine(1_000.0, 0.05, 160)));
        // Faint breath/room noise (-52 dBFS) is rejected.
        assert!(!pitch_calibration_frame_eligible(&sine(140.0, 0.0025, 160)));
        // Non-FMA IEEE-754 threshold boundary frame matches CUDA `__fmul_rn`/`__fadd_rn`.
        let mut boundary_frame = vec![0.0_f32; 160];
        boundary_frame[..80].fill(0.0002_f32);
        boundary_frame[80..].fill(-0.0070682378_f32);
        assert!(!pitch_calibration_frame_eligible(&boundary_frame));
        // High-frequency hiss / noisy breath (4,000 Hz ZCR ~ 0.50) is rejected even when loud.
        assert!(!pitch_calibration_frame_eligible(&sine(4_000.0, 0.08, 160)));

        // Build a 281-frame window: 120 frames of noisy hiss with spurious 400 Hz F0,
        // then 80 frames of clean 140 Hz speech. Masked calibration must ignore the
        // hiss frames and lock to 140 Hz -> 255 Hz (+10 st).
        let frames = 281;
        let mut wave = vec![0.0_f32; frames * 160];
        let mut raw_f0 = vec![0.0_f32; frames];
        for f in 0..120 {
            let hiss = sine(4_500.0, 0.05, 160);
            wave[f * 160..(f + 1) * 160].copy_from_slice(&hiss);
            raw_f0[f] = 400.0; // spurious breath F0
        }
        let mut mask = Vec::new();
        compute_pitch_calibration_mask_into(&wave, frames, &mut mask);
        let mut matcher = PitchMatcher::default();
        // With only hiss frames present, calibration must NOT lock!
        assert_eq!(
            matcher.resolve_masked(&raw_f0, &mask, AutoPitchConfig::default(), 0.0, true),
            0.0
        );
        assert_eq!(matcher.offset(), None);

        // Once 80 frames of real 140 Hz speech arrive, calibration locks accurately to +10 st.
        for f in 120..200 {
            let speech = sine(140.0, 0.08, 160);
            wave[f * 160..(f + 1) * 160].copy_from_slice(&speech);
            raw_f0[f] = 140.0;
        }
        compute_pitch_calibration_mask_into(&wave, frames, &mut mask);
        assert_eq!(
            matcher.resolve_masked(&raw_f0, &mask, AutoPitchConfig::default(), 0.0, true),
            10.0
        );
        assert_eq!(matcher.offset(), Some(10.0));
    }
}
