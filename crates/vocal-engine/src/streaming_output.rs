//! Time-aligned envelope matching and speech-safe overlap joining.
//!
//! A decoder tail starts before the newest input chunk. Envelope matching must
//! use that same source interval, before SOLA moves/crossfades either waveform.

use crate::pipeline;

/// Select the source interval represented by a cropped decoder waveform.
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
    gains: Vec<f32>,
    hop_energy: Vec<f64>,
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
    let mut scratch = RmsMixScratch::default();
    apply_realtime_rms_mix_with_scratch(
        source,
        source_rate,
        output,
        output_rate,
        rate,
        &mut scratch,
    );
}

#[cfg_attr(
    not(any(
        feature = "cpu-graph",
        feature = "directml",
        feature = "tensorrt-rtx",
        test
    )),
    allow(dead_code)
)]
pub(crate) fn apply_realtime_rms_mix_with_scratch(
    source: &[f32],
    source_rate: u32,
    output: &mut [f32],
    output_rate: u32,
    rate: f32,
    scratch: &mut RmsMixScratch,
) {
    if rate >= 1.0 || source.is_empty() || output.is_empty() {
        return;
    }
    rms_envelope_into(
        source,
        source_rate,
        &mut scratch.hop_energy,
        &mut scratch.source_rms,
    );
    rms_envelope_into(
        output,
        output_rate,
        &mut scratch.hop_energy,
        &mut scratch.output_rms,
    );
    let hop = (output_rate / 100).max(1) as usize;
    let exponent = 1.0 - rate.clamp(0.0, 1.0);
    let frame_count = scratch.output_rms.len();
    let src_last = scratch.source_rms.len() - 1;
    // Precompute per-frame gain once per 10 ms hop (~30-90 `powf` calls)
    // instead of calling `powf` on every output sample (~15,000-33,600 calls).
    scratch.gains.clear();
    scratch.gains.reserve(frame_count);
    for (frame, &out_r) in scratch.output_rms.iter().enumerate() {
        let src_r = scratch.source_rms[frame.min(src_last)];
        // WebUI floors decoder RMS at 1e-3 to avoid amplifying near-silence.
        scratch.gains.push((src_r / out_r.max(1e-3)).powf(exponent));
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
    let inv_window = 1.0 / (2 * half) as f64;
    result.clear();
    result.reserve(frames + 1);
    // Standard sample rates satisfy `half == 2 * hop`. Summing per-hop energy
    // buckets avoids allocating a full-length `Vec<f64>` prefix array and has
    // zero floating-point subtraction drift on silent tails.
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
            let sum = if frame == frames && !exact_multiple {
                let start = samples.len().saturating_sub(half);
                samples[start..]
                    .iter()
                    .map(|&s| {
                        let v = f64::from(s);
                        v * v
                    })
                    .sum::<f64>()
            } else {
                let first = frame.saturating_sub(2);
                let last = (frame + 2).min(hop_energy.len());
                hop_energy[first..last].iter().sum::<f64>()
            };
            result.push((sum * inv_window).sqrt() as f32);
        }
    } else {
        for frame in 0..=frames {
            let center = (frame * hop).min(samples.len());
            let start = center.saturating_sub(half);
            let end = center.saturating_add(half).min(samples.len());
            let sum = samples[start..end]
                .iter()
                .map(|&s| {
                    let v = f64::from(s);
                    v * v
                })
                .sum::<f64>();
            result.push((sum * inv_window).sqrt() as f32);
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
