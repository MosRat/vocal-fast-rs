//! Time-aligned envelope matching, input-referenced silence gating, and
//! speech-safe overlap joining.
//!
//! A decoder tail starts before the newest input chunk. Envelope matching and
//! silence gating must use that same source interval, before SOLA moves or
//! crossfades either waveform.

use crate::pipeline;

/// 4 dB hysteresis prevents gate chatter when mic noise hovers near threshold.
const GATE_HYSTERESIS_DB: f32 = 4.0;
/// 40 ms hold (4 × 10 ms hops) keeps soft syllable tails and short consonant
/// pauses open before beginning release.
const GATE_HOLD_HOPS: usize = 4;
/// 80 ms linear release (8 × 10 ms hops) fades trailing noise out smoothly.
const GATE_RELEASE_STEP: f32 = 1.0 / 8.0;
/// Cap maximum upward RMS boost (+12 dB) so brief near-silent decoder dips do
/// not explode into loud gain bursts.
const MAX_RMS_GAIN: f32 = 4.0;

#[derive(Clone, Copy, Debug, Default)]
struct GateState {
    advance_remainder_16k: usize,
    open: bool,
    hold_remaining: usize,
    env: f32,
}

impl GateState {
    fn step(&mut self, src_rms: f32, open_rms: f32, close_rms: f32) -> f32 {
        if self.open {
            if src_rms >= close_rms {
                self.hold_remaining = GATE_HOLD_HOPS;
                self.env = 1.0;
            } else if self.hold_remaining > 0 {
                self.hold_remaining -= 1;
                self.env = 1.0;
            } else {
                self.open = false;
                self.env = (self.env - GATE_RELEASE_STEP).max(0.0);
            }
        } else if src_rms >= open_rms {
            self.open = true;
            self.hold_remaining = GATE_HOLD_HOPS;
            self.env = 1.0;
        } else {
            self.env = (self.env - GATE_RELEASE_STEP).max(0.0);
        }
        self.env
    }
}

/// Select the source interval represented by a cropped decoder waveform.
#[cfg(test)]
pub(crate) fn decoder_source_tail(
    window: &[f32],
    decoded_samples: usize,
    decoded_rate: u32,
) -> &[f32] {
    let frames = pipeline::resampled_len(decoded_samples, decoded_rate, 16_000);
    &window[window.len().saturating_sub(frames)..]
}

#[derive(Default)]
pub(crate) struct RmsMixScratch {
    source_rms: Vec<f32>,
    output_rms: Vec<f32>,
    gate_env: Vec<f32>,
    gains: Vec<f32>,
    hop_energy: Vec<f64>,
    gate_state: GateState,
}

impl RmsMixScratch {
    #[cfg_attr(
        not(any(
            feature = "cpu-graph",
            feature = "directml",
            feature = "tensorrt-rtx",
            test
        )),
        allow(dead_code)
    )]
    pub(crate) fn reset(&mut self) {
        self.gate_state = GateState::default();
    }
}

/// RVC/WebUI-style centered 40 ms RMS, sampled every 10 ms and interpolated.
/// Unlike a callback-wide gain, this preserves attacks/releases inside a block.
#[cfg(test)]
pub(crate) fn apply_realtime_rms_mix(
    source: &[f32],
    source_rate: u32,
    output: &mut [f32],
    output_rate: u32,
    rate: f32,
) {
    debug_assert_eq!(source_rate, 16_000);
    let mut scratch = RmsMixScratch::default();
    apply_realtime_dynamics_with_scratch(
        source,
        source.len(),
        source_rate,
        source.len(),
        output,
        output_rate,
        rate,
        vocal_types::RESPONSE_THRESHOLD_OFF_DB,
        &mut scratch,
    );
}

/// Apply input-referenced silence gating and RVC/WebUI-style centered 40 ms
/// RMS envelope matching on the time-aligned decoder tail inside `window_16k`.
///
/// `advance_samples_16k` is the number of new 16 kHz input samples advanced
/// between consecutive calls (the streaming chunk size for overlapping F0
/// revisions, or the block length for non-overlapping non-F0 blocks). Carrying
/// the gate state forward by `advance_samples_16k` ensures sustained hysteresis
/// and hold/release state stay identical across consecutive SOLA overlaps even
/// on short-history profiles (`11,200` samples) or multi-second quiet holds.
#[cfg_attr(
    not(any(
        feature = "cpu-graph",
        feature = "directml",
        feature = "tensorrt-rtx",
        test
    )),
    allow(dead_code)
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_realtime_dynamics_with_scratch(
    window_16k: &[f32],
    decoded_samples: usize,
    decoded_rate: u32,
    advance_samples_16k: usize,
    output: &mut [f32],
    output_rate: u32,
    rms_mix_rate: f32,
    response_threshold_db: f32,
    scratch: &mut RmsMixScratch,
) {
    let gate_enabled = response_threshold_db.is_finite()
        && response_threshold_db > vocal_types::RESPONSE_THRESHOLD_OFF_DB;
    let rms_enabled = rms_mix_rate < 1.0;
    if !gate_enabled {
        scratch.gate_state = GateState::default();
    }
    if (!gate_enabled && !rms_enabled)
        || window_16k.is_empty()
        || output.is_empty()
        || decoded_samples == 0
        || decoded_rate == 0
    {
        return;
    }
    let source_len =
        pipeline::resampled_len(decoded_samples, decoded_rate, 16_000).min(window_16k.len());
    if source_len == 0 {
        return;
    }
    let source_start = window_16k.len() - source_len;
    const SRC_HOP_16K: usize = 160;
    // Include up to 2 hops (20 ms) of left context so the centered 40 ms RMS
    // window at `source[0]` sees the same real history as the previous
    // revision saw at `source[advance_hops]`.
    let preroll_hops = (source_start / SRC_HOP_16K).min(2);
    let source_with_preroll = &window_16k[source_start - preroll_hops * SRC_HOP_16K..];

    rms_envelope_into(
        source_with_preroll,
        16_000,
        &mut scratch.hop_energy,
        &mut scratch.source_rms,
    );

    if gate_enabled {
        let open_rms = 10.0_f32.powf(response_threshold_db / 20.0);
        let close_rms = 10.0_f32.powf((response_threshold_db - GATE_HYSTERESIS_DB) / 20.0);
        let source_frames = scratch.source_rms.len().saturating_sub(preroll_hops);
        let accumulated =
            advance_samples_16k.saturating_add(scratch.gate_state.advance_remainder_16k);
        scratch.gate_state.advance_remainder_16k = accumulated % SRC_HOP_16K;
        let advance_hops = (accumulated / SRC_HOP_16K).min(source_frames);
        scratch.gate_env.clear();
        scratch.gate_env.reserve(source_frames);
        let mut state = scratch.gate_state;
        let mut next_state = state;
        for (frame, &src_r) in scratch.source_rms[preroll_hops..].iter().enumerate() {
            if frame == advance_hops {
                next_state = state;
            }
            let env = state.step(src_r, open_rms, close_rms);
            scratch.gate_env.push(env);
        }
        if advance_hops >= source_frames {
            next_state = state;
        }
        scratch.gate_state = next_state;
    }

    let hop = (output_rate / 100).max(1) as usize;
    let frame_count = if rms_enabled {
        rms_envelope_into(
            output,
            output_rate,
            &mut scratch.hop_energy,
            &mut scratch.output_rms,
        );
        scratch.output_rms.len()
    } else {
        output.len().div_ceil(hop) + 1
    };

    let exponent = 1.0 - rms_mix_rate.clamp(0.0, 1.0);
    let src_last = scratch.source_rms.len() - 1;
    let gate_last = scratch.gate_env.len().saturating_sub(1);
    // Precompute per-frame combined gain once per 10 ms hop (~30-90 calls)
    // instead of per output sample (~15,000-33,600 calls).
    scratch.gains.clear();
    scratch.gains.reserve(frame_count);
    for frame in 0..frame_count {
        let src_idx = (preroll_hops + frame).min(src_last);
        let rms_gain = if rms_enabled {
            let src_r = scratch.source_rms[src_idx];
            let out_r = scratch.output_rms[frame];
            // WebUI floors decoder RMS at 1e-3; cap upward boost to avoid
            // amplifying brief near-silent decoder dips into bursts.
            (src_r / out_r.max(1e-3)).powf(exponent).min(MAX_RMS_GAIN)
        } else {
            1.0
        };
        let gate_gain = if gate_enabled && !scratch.gate_env.is_empty() {
            scratch.gate_env[frame.min(gate_last)]
        } else {
            1.0
        };
        scratch.gains.push(rms_gain * gate_gain);
    }

    let inv_hop = 1.0 / hop as f32;
    let last_gain = frame_count - 1;
    for (frame, chunk) in output.chunks_mut(hop).enumerate() {
        let left = scratch.gains[frame.min(last_gain)];
        let right = scratch.gains[(frame + 1).min(last_gain)];
        let step = (right - left) * inv_hop;
        let mut gain = left;
        for sample in chunk {
            *sample *= gain;
            gain += step;
        }
    }
}

fn rms_envelope_into(samples: &[f32], rate: u32, hop_energy: &mut Vec<f64>, result: &mut Vec<f32>) {
    let hop = (rate / 100).max(1) as usize;
    let half = (rate / 50).max(1) as usize;
    let frames = samples.len().div_ceil(hop);
    result.clear();
    result.reserve(frames + 1);
    // Standard sample rates satisfy `half == 2 * hop`. Summing per-hop energy
    // buckets avoids allocating a full-length `Vec<f64>` prefix array and has
    // zero floating-point subtraction drift on silent tails. Always normalize
    // by the actual clamped window sample count so slices with and without
    // left preroll report identical RMS on steady signals (preventing periodic
    // boundary gain jumps on non-SOLA blocks).
    if half == 2 * hop {
        hop_energy.clear();
        hop_energy.reserve(frames);
        for chunk in samples.chunks(hop) {
            let mut sum = 0.0_f64;
            for &s in chunk {
                let v = f64::from(s);
                sum += v * v;
            }
            hop_energy.push(sum);
        }
        let exact_multiple = samples.len().is_multiple_of(hop);
        for frame in 0..=frames {
            let (sum, count) = if frame == frames && !exact_multiple {
                let start = samples.len().saturating_sub(half);
                let slice = &samples[start..];
                let sum = slice
                    .iter()
                    .map(|&s| {
                        let v = f64::from(s);
                        v * v
                    })
                    .sum::<f64>();
                (sum, slice.len())
            } else {
                let first = frame.saturating_sub(2);
                let last = (frame + 2).min(hop_energy.len());
                let start_sample = (first * hop).min(samples.len());
                let end_sample = (last * hop).min(samples.len());
                (
                    hop_energy[first..last].iter().sum::<f64>(),
                    end_sample.saturating_sub(start_sample),
                )
            };
            result.push(if count == 0 {
                0.0
            } else {
                (sum / count as f64).sqrt() as f32
            });
        }
    } else {
        for frame in 0..=frames {
            let center = (frame * hop).min(samples.len());
            let start = center.saturating_sub(half);
            let end = center.saturating_add(half).min(samples.len());
            let count = end.saturating_sub(start);
            let sum = samples[start..end]
                .iter()
                .map(|&s| {
                    let v = f64::from(s);
                    v * v
                })
                .sum::<f64>();
            result.push(if count == 0 {
                0.0
            } else {
                (sum / count as f64).sqrt() as f32
            });
        }
    }
}

pub(crate) struct StreamingOutputJoiner {
    sample_rate: u32,
    crossfade_samples: usize,
    sola_search_samples: usize,
    sola_buffer: Vec<f32>,
    full_fade: Vec<f32>,
    ramp_fade: Vec<f32>,
    energy_prefix: Vec<f64>,
    initialized: bool,
    offset: usize,
}

fn build_fade_lut(len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![1.0];
    }
    let scale = 0.5 * std::f32::consts::PI / (len - 1) as f32;
    (0..len)
        .map(|i| {
            let s = (i as f32 * scale).sin();
            s * s
        })
        .collect()
}

impl StreamingOutputJoiner {
    pub(crate) fn new(sample_rate: u32, crossfade_16k: usize, search_16k: usize) -> Self {
        let crossfade_samples = pipeline::resampled_len(crossfade_16k, 16_000, sample_rate);
        let sola_search_samples = pipeline::resampled_len(search_16k, 16_000, sample_rate);
        let ramp = ((sample_rate / 200).max(1) as usize).min(crossfade_samples);
        Self {
            sample_rate,
            crossfade_samples,
            sola_search_samples,
            sola_buffer: vec![0.0; crossfade_samples],
            full_fade: build_fade_lut(crossfade_samples),
            ramp_fade: build_fade_lut(ramp),
            energy_prefix: Vec::with_capacity(crossfade_samples + sola_search_samples + 1),
            initialized: false,
            offset: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.sola_buffer.fill(0.0);
        self.initialized = false;
        self.offset = 0;
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub(crate) fn required_samples(&self, block: usize) -> usize {
        block
            .saturating_add(self.crossfade_samples)
            .saturating_add(self.sola_search_samples)
    }

    #[cfg(test)]
    pub(crate) fn process(&mut self, audio: &[f32], block: usize) -> Vec<f32> {
        let mut output = Vec::new();
        self.process_into(audio, block, &mut output);
        output
    }

    pub(crate) fn process_into(&mut self, audio: &[f32], block: usize, output: &mut Vec<f32>) {
        output.clear();
        if block == 0 {
            return;
        }
        let required = self.required_samples(block);
        let padded;
        let input = if audio.len() < required {
            padded = {
                let mut samples = audio.to_vec();
                samples.resize(required, 0.0);
                samples
            };
            padded.as_slice()
        } else {
            audio
        };
        let overlap = self.crossfade_samples.min(block);
        let search = &input[..self.crossfade_samples + self.sola_search_samples];
        // Weak/noisy matches have no useful phase information. Preserve the
        // last position instead of randomly skipping up to 10 ms of consonants.
        let mut cached_alignment: Option<Alignment> = None;
        if self.initialized {
            let alignment = find_sola_alignment_with_scratch(
                &self.sola_buffer,
                search,
                self.sola_search_samples,
                &mut self.energy_prefix,
            );
            if alignment.correlation >= 0.35 {
                self.offset = alignment.offset;
                if overlap == self.crossfade_samples {
                    cached_alignment = Some(alignment);
                }
            }
        }
        let current = &input[self.offset..];
        output.extend_from_slice(&current[..block]);
        let (previous_energy, current_energy, corr_val) = if let Some(a) = cached_alignment {
            (a.previous_energy, a.current_energy, a.correlation)
        } else {
            let pe = energy(&self.sola_buffer[..overlap]);
            let ce = energy(&current[..overlap]);
            let denom = (pe * ce).sqrt();
            let c = if denom <= 1e-12 {
                0.0
            } else {
                dot_f32(&self.sola_buffer[..overlap], &current[..overlap]) / denom
            };
            (pe, ce, c)
        };
        let ramp = ((self.sample_rate / 200).max(1) as usize).min(overlap);
        let onset = !self.initialized || previous_energy * 16.0 < current_energy;
        let release = !onset && current_energy * 16.0 < previous_energy;
        let correlation = corr_val.clamp(0.0, 1.0) as f32;
        if overlap > 0 {
            let (start, length) = if onset {
                (0, ramp)
            } else if release {
                (overlap - ramp, ramp)
            } else {
                (0, overlap)
            };
            // Prefix before `start` has `new_weight == 0.0` -> keep `sola_buffer`.
            if start > 0 {
                output[..start].copy_from_slice(&self.sola_buffer[..start]);
            }
            // Suffix after `start + length` has `new_weight == 1.0` -> already `current`.
            let lut_slice = if length == self.crossfade_samples {
                Some(self.full_fade.as_slice())
            } else if length == self.ramp_fade.len() {
                Some(self.ramp_fade.as_slice())
            } else {
                None
            };
            let end = start + length;
            for index in start..end {
                let new_weight = if let Some(lut) = lut_slice {
                    lut[index - start]
                } else if length <= 1 {
                    1.0
                } else {
                    let phase = (index - start) as f32 / (length - 1) as f32;
                    let s = (0.5 * std::f32::consts::PI * phase).sin();
                    s * s
                };
                let old_weight = 1.0 - new_weight;
                // Correlated voiced overlaps keep unity gain. Uncorrelated breath
                // and consonant noise use equal power, avoiding the usual level dip.
                let power = old_weight * old_weight
                    + new_weight * new_weight
                    + 2.0 * correlation * old_weight * new_weight;
                output[index] = (self.sola_buffer[index] * old_weight
                    + current[index] * new_weight)
                    / power.sqrt().max(std::f32::consts::FRAC_1_SQRT_2);
            }
        }
        self.sola_buffer
            .copy_from_slice(&current[block..block + self.crossfade_samples]);
        self.initialized = true;
    }
}

fn energy(samples: &[f32]) -> f64 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let (chunks, rem) = samples.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        s0 += a * a;
        s1 += b * b;
        s2 += c * c;
        s3 += d * d;
    }
    let mut total = f64::from(s0) + f64::from(s1) + f64::from(s2) + f64::from(s3);
    for &sample in rem {
        let v = f64::from(sample);
        total += v * v;
    }
    total
}

fn dot_f32(left: &[f32], right: &[f32]) -> f64 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let (lc, lrem) = left.as_chunks::<4>();
    let (rc, rrem) = right.as_chunks::<4>();
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in lc.iter().zip(rc) {
        s0 += a0 * b0;
        s1 += a1 * b1;
        s2 += a2 * b2;
        s3 += a3 * b3;
    }
    let mut total = f64::from(s0) + f64::from(s1) + f64::from(s2) + f64::from(s3);
    for (&a, &b) in lrem.iter().zip(rrem) {
        total += f64::from(a) * f64::from(b);
    }
    total
}

struct Alignment {
    offset: usize,
    correlation: f64,
    previous_energy: f64,
    current_energy: f64,
}

#[cfg(test)]
fn find_sola_alignment(previous: &[f32], candidates: &[f32], search: usize) -> Alignment {
    let mut scratch = Vec::new();
    find_sola_alignment_with_scratch(previous, candidates, search, &mut scratch)
}

fn find_sola_alignment_with_scratch(
    previous: &[f32],
    candidates: &[f32],
    search: usize,
    energy_prefix: &mut Vec<f64>,
) -> Alignment {
    let overlap = previous.len();
    let previous_energy = energy(previous);
    let mut result = Alignment {
        offset: 0,
        correlation: 0.0,
        previous_energy,
        current_energy: 0.0,
    };
    // Below -80 dBFS, decoder residue cannot establish a reliable alignment.
    let min_energy = overlap as f64 * 1e-8;
    if overlap == 0 || previous_energy < min_energy || candidates.len() < overlap {
        return result;
    }
    let max_offset = search.min(candidates.len() - overlap);
    let active_len = max_offset + overlap;
    energy_prefix.clear();
    energy_prefix.reserve(active_len + 1);
    energy_prefix.push(0.0);
    let mut running = 0.0_f64;
    for &sample in &candidates[..active_len] {
        let v = f64::from(sample);
        running += v * v;
        energy_prefix.push(running);
    }
    let inv_prev_sqrt = 1.0 / previous_energy.sqrt();
    for offset in 0..=max_offset {
        let candidate_energy = (energy_prefix[offset + overlap] - energy_prefix[offset]).max(0.0);
        if candidate_energy < min_energy {
            continue;
        }
        let numerator = dot_f32(previous, &candidates[offset..offset + overlap]);
        let score = numerator * inv_prev_sqrt / candidate_energy.sqrt();
        if score > result.correlation {
            result = Alignment {
                offset,
                correlation: score,
                previous_energy,
                current_energy: candidate_energy,
            };
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onset_after_silence_keeps_weak_consonant() {
        let mut joiner = StreamingOutputJoiner::new(16_000, 800, 160);
        joiner.process(&vec![0.0; 4960], 4000);
        let mut audio = vec![0.0; 4960];
        audio[160..320].fill(0.01); // a short 10 ms consonant after silence
        let output = joiner.process(&audio, 4000);
        assert_eq!(&output[160..320], &audio[160..320]);
    }

    #[test]
    fn silent_decoder_revision_preserves_previous_release() {
        let mut joiner = StreamingOutputJoiner::new(16_000, 800, 160);
        let mut audio = vec![0.0; 4960];
        audio[4000..4400].fill(0.1);
        joiner.process(&audio, 4000);
        let output = joiner.process(&vec![0.0; 4960], 4000);
        assert_eq!(&output[..400], &audio[4000..4400]);
        assert!(output[800..].iter().all(|&sample| sample == 0.0));
    }

    #[test]
    fn correlated_overlap_keeps_unity_gain_and_length() {
        let mut joiner = StreamingOutputJoiner::new(16_000, 800, 160);
        joiner.process(&vec![0.2; 4960], 4000);
        let output = joiner.process(&vec![0.2; 4960], 4000);
        assert_eq!(output.len(), 4000);
        assert!(output.iter().all(|&sample| (sample - 0.2).abs() < 1e-6));
    }

    #[test]
    fn uncorrelated_overlap_preserves_noise_power() {
        let mut joiner = StreamingOutputJoiner::new(16_000, 800, 0);
        let mut previous = vec![0.0; 4800];
        for (i, sample) in previous[4000..].iter_mut().enumerate() {
            *sample = if i % 2 == 0 { 0.1 } else { -0.1 };
        }
        joiner.process(&previous, 4000);
        let current: Vec<_> = (0..4800)
            .map(|i| if i % 4 < 2 { 0.1 } else { -0.1 })
            .collect();
        let output = joiner.process(&current, 4000);
        let rms = (energy(&output[..800]) / 800.0).sqrt();
        assert!((rms - 0.1).abs() < 0.001, "noise RMS: {rms}");
    }

    #[test]
    fn reset_clears_alignment_and_overlap() {
        let mut joiner = StreamingOutputJoiner::new(16_000, 800, 160);
        joiner.process(&vec![0.2; 4960], 4000);
        joiner.reset();
        assert!(
            joiner
                .process(&vec![0.0; 4960], 4000)
                .iter()
                .all(|&s| s == 0.0)
        );
        assert_eq!(joiner.offset, 0);
    }

    #[test]
    fn an_unreliable_match_keeps_the_existing_time_position() {
        let mut joiner = StreamingOutputJoiner::new(16_000, 800, 160);
        joiner.initialized = true;
        joiner.offset = 73;
        joiner.sola_buffer.fill(1e-6);
        let mut input = vec![0.0; 4960];
        input[73 + 160..73 + 320].fill(0.01);
        let output = joiner.process(&input, 4000);
        assert_eq!(joiner.offset, 73);
        assert_eq!(&output[160..320], &input[233..393]);
    }

    #[test]
    fn onset_and_release_work_at_public_sample_rates() {
        for rate in [16_000, 44_100, 48_000, 96_000] {
            let mut joiner = StreamingOutputJoiner::new(rate, 800, 160);
            let block = pipeline::resampled_len(4000, 16000, rate);
            let start = (rate / 100) as usize;
            let len = joiner.required_samples(block);
            let mut input = vec![0.0; len];
            input[start..2 * start].fill(0.01);
            input[block + start..block + 2 * start].fill(0.01);
            let onset = joiner.process(&input, block);
            assert_eq!(onset.len(), block);
            assert_eq!(&onset[start..2 * start], &input[start..2 * start]);
            let release = joiner.process(&vec![0.0; len], block);
            assert_eq!(
                &release[start..2 * start],
                &input[block + start..block + 2 * start]
            );
        }
    }

    #[test]
    fn disabled_overlap_and_empty_block() {
        let mut joiner = StreamingOutputJoiner::new(16_000, 0, 0);
        assert_eq!(joiner.process(&[1., 2., 3., 4.], 4), [1., 2., 3., 4.]);
        assert!(joiner.process(&[], 0).is_empty());
    }

    #[test]
    fn correlation_search_requires_a_real_signal() {
        assert_eq!(
            find_sola_alignment(&[1., 0., 0., 0.], &[0., 0., 0., 1., 0., 0., 0.], 3).offset,
            3
        );
        assert_eq!(
            find_sola_alignment(&[1e-6; 4], &[1e-6; 7], 3).correlation,
            0.0
        );
    }

    #[test]
    fn envelope_uses_decoder_interval_and_retains_tail_inside_silent_new_chunk() {
        let mut window = vec![0.0; 44960];
        window[40000..40960].fill(0.1); // voice ends before the newest chunk
        let source = decoder_source_tail(&window, 12400, 40000);
        assert_eq!(source.len(), 4960);
        let mut output = vec![0.2; 14880];
        apply_realtime_rms_mix(source, 16000, &mut output, 48000, 0.0);
        assert!(
            output[1000] > 0.05,
            "old voiced tail must survive a new silent chunk"
        );
        assert!(output[6000..].iter().all(|&s| s == 0.0));
        let jump = output
            .windows(2)
            .map(|s| (s[1] - s[0]).abs())
            .fold(0., f32::max);
        assert!(
            jump < 0.001,
            "envelope gain must interpolate continuously: {jump}"
        );
    }

    #[test]
    fn synth_volume_policy_is_a_noop() {
        let mut output = vec![0.2; 100];
        apply_realtime_rms_mix(&[0.; 100], 16000, &mut output, 16000, 1.0);
        assert_eq!(output, vec![0.2; 100]);
    }

    #[test]
    fn sub_hop_blocks_advance_hold_and_release() {
        let mut scratch = RmsMixScratch::default();
        scratch.gate_state.step(1., 0.1, 0.05);
        for _ in 0..5 {
            apply_realtime_dynamics_with_scratch(
                &[0.; 1600],
                1600,
                16000,
                64,
                &mut [0.2; 1600],
                16000,
                1.,
                -35.,
                &mut scratch,
            );
        }
        assert_eq!(scratch.gate_state.hold_remaining, GATE_HOLD_HOPS - 2);
        for _ in 0..32 {
            apply_realtime_dynamics_with_scratch(
                &[0.; 1600],
                1600,
                16000,
                64,
                &mut [0.2; 1600],
                16000,
                1.,
                -35.,
                &mut scratch,
            );
        }
        assert_eq!(scratch.gate_state.env, 0.);
    }
    #[test]
    fn silence_gate_mutes_quiet_breath_even_when_rms_mix_is_one() {
        // Quiet input around -52 dBFS (~0.0025), gate at -40 dBFS (0.01).
        let window = vec![0.0025; 44_960];
        let mut output = vec![0.15; 14_880]; // simulated breath hallucination at 48 kHz
        let mut scratch = RmsMixScratch::default();
        apply_realtime_dynamics_with_scratch(
            &window,
            12_400,
            40_000,
            4_000,
            &mut output,
            48_000,
            1.0,
            -40.0,
            &mut scratch,
        );
        assert!(
            output.iter().all(|&s| s == 0.0),
            "sub-threshold breath must be muted even when rms_mix_rate == 1.0"
        );
    }

    #[test]
    fn silence_gate_opens_smoothly_for_speech_holds_and_releases_without_clicks() {
        let mut window = vec![0.0; 44_960];
        // Active speech from 40_960..42_560 (100 ms inside the 310 ms tail 40_000..44_960).
        window[40_960..42_560].fill(0.1); // -20 dBFS, well above -35 dBFS gate
        let mut output = vec![0.2; 14_880]; // 310 ms at 48 kHz
        let mut scratch = RmsMixScratch::default();
        apply_realtime_dynamics_with_scratch(
            &window,
            12_400,
            40_000,
            4_000,
            &mut output,
            48_000,
            1.0,
            -35.0,
            &mut scratch,
        );
        // Leading silence stays muted (first 30 ms).
        assert!(output[..1440].iter().all(|&s| s == 0.0));
        // Speech region passes at full unity gain (around 70..140 ms -> 3360..6720).
        assert!(
            output[3360..6720].iter().all(|&s| (s - 0.2).abs() < 1e-5),
            "voiced region must pass at unity gain"
        );
        // Trailing silence after hold (40 ms) + release (80 ms) returns to 0.
        assert!(
            output[14_400..].iter().all(|&s| s == 0.0),
            "tail after hold + release must close cleanly"
        );
        // No abrupt sample-to-sample clicks.
        let max_jump = output
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_jump < 0.002,
            "gate transitions must be smooth: {max_jump}"
        );
    }

    #[test]
    fn silence_gate_state_matches_across_overlapping_sola_revisions_and_long_hysteresis() {
        // Speech opens the gate in revision 0, then input drops into the hysteresis
        // band (-42 dBFS for a -40 dBFS threshold / -44 dBFS close threshold) for
        // over 1 second (4 consecutive revisions) before falling silent.
        let quiet_in_hysteresis = 10.0_f32.powf(-42.0 / 20.0);
        let mut stream = vec![0.0; 44_960 + 4 * 4_000];
        stream[40_000..41_600].fill(0.1); // 100 ms speech
        stream[41_600..56_000].fill(quiet_in_hysteresis); // 900 ms in hysteresis band

        let mut scratch = RmsMixScratch::default();
        let mut prev_out = vec![0.25; 14_880];
        for rev in 0..5 {
            let start = rev * 4_000;
            let win = &stream[start..start + 44_960];
            let mut out = vec![0.25; 14_880];
            apply_realtime_dynamics_with_scratch(
                win,
                12_400,
                40_000,
                4_000,
                &mut out,
                48_000,
                1.0,
                -40.0,
                &mut scratch,
            );
            if rev > 0 {
                // Compare SOLA crossfade overlap: prev_out[12_000..14_400] (50 ms) vs out[0..2_400].
                let max_diff = prev_out[12_000..14_400]
                    .iter()
                    .zip(&out[..2_400])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "SOLA overlap gate gain diverged at revision {rev} (max_diff={max_diff})"
                );
            }
            if rev <= 3 {
                // Sustained -42 dBFS audio inside hysteresis band must stay open!
                assert!(
                    out[4_800..12_000].iter().all(|&s| (s - 0.25).abs() < 1e-5),
                    "gate prematurely closed during sustained hysteresis at revision {rev}"
                );
            }
            prev_out = out;
        }
    }

    #[test]
    fn rms_mix_has_unity_gain_at_block_boundaries_when_source_has_preroll() {
        // Non-F0 / block boundary regression: constant equal-amplitude input
        // (with preroll history) and constant equal-amplitude output (no preroll)
        // must produce exact unity gain at sample 0 with no 1.275x/1.414x jump.
        let window = vec![0.2; 44_960];
        let mut output = vec![0.2; 4_800]; // 100 ms @ 48 kHz
        let mut scratch = RmsMixScratch::default();
        apply_realtime_dynamics_with_scratch(
            &window,
            4_800,
            48_000,
            1_600,
            &mut output,
            48_000,
            0.3,
            vocal_types::RESPONSE_THRESHOLD_OFF_DB,
            &mut scratch,
        );
        let max_err = output
            .iter()
            .map(|&s| (s - 0.2).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "boundary RMS mismatch caused gain discontinuity: max_err={max_err}"
        );
    }

    #[test]
    fn rms_mix_caps_upward_boost_on_near_silent_decoder_dip() {
        let window = vec![0.3; 1600];
        let mut output = vec![0.001; 1600];
        apply_realtime_rms_mix(&window, 16_000, &mut output, 16_000, 0.0);
        assert!(
            output.iter().all(|&s| s <= 0.001 * MAX_RMS_GAIN + 1e-6),
            "RMS boost must stay bounded on near-silent decoder output"
        );
    }

    #[test]
    #[ignore = "requires VOCAL_DSP_TRACE_DIR from the DirectML streaming validator"]
    fn replay_real_decoder_tails() {
        let dir = std::path::PathBuf::from(std::env::var_os("VOCAL_DSP_TRACE_DIR").unwrap());
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("trace.json")).unwrap()).unwrap();
        let rate = metadata["sample_rate"].as_u64().unwrap() as u32;
        let advance = metadata["advance_samples"].as_u64().unwrap() as usize;
        let chunks = metadata["chunks"].as_u64().unwrap() as usize;
        let block = pipeline::resampled_len(advance, 16000, rate);
        let mut joiner = StreamingOutputJoiner::new(rate, 800, 160);
        let mut output = Vec::new();
        for i in 0..chunks {
            let bytes = std::fs::read(dir.join(format!("{i:04}/audio.bin"))).unwrap();
            let audio: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            if i < 13 {
                output.extend(std::iter::repeat_n(0.0, block));
            } else {
                output.extend(joiner.process(&audio, block));
            }
        }
        assert!(output.iter().all(|s| s.is_finite()));
        vocal_audio::write_wav_pcm16(dir.join("../trace-after.wav"), rate, &output).unwrap();
    }
}
