//! Audio format and streaming-window adapters shared by engine backends.
//!
//! The neural backends consume mono 16 kHz windows, while the public engine
//! contract uses interleaved PCM in the caller's format.  Keeping these
//! conversions here prevents each backend from growing its own subtly
//! different crop, padding, and channel handling rules.

use std::collections::VecDeque;

use vocal_types::AudioFormat;

use crate::EngineError;
#[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
pub(crate) use crate::streaming_output::StreamingOutputJoiner;

#[derive(Clone, Debug)]
pub struct GraphStreamConfig {
    pub chunk_samples_16k: usize,
    pub crossfade_samples_16k: usize,
    pub sola_search_samples_16k: usize,
    /// Diagnostic startup muting. Normal sessions publish zero-padded context
    /// tails immediately so speaking just after Start does not lose audio.
    pub warmup: bool,
}
impl Default for GraphStreamConfig {
    fn default() -> Self {
        Self {
            chunk_samples_16k: 4000,
            crossfade_samples_16k: 800,
            sola_search_samples_16k: 160,
            warmup: false,
        }
    }
}
impl GraphStreamConfig {
    pub fn for_window(samples: usize) -> Self {
        if samples == 11200 {
            Self {
                chunk_samples_16k: 8192,
                crossfade_samples_16k: 1365,
                sola_search_samples_16k: 192,
                warmup: false,
            }
        } else {
            Self::default()
        }
    }
}
/// Format conversion and validated output shared by the native streaming engines.
#[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
#[derive(Default)]
pub(crate) struct StreamingBackendAdapter {
    input: Option<(AudioFormat, crate::streaming_resampler::ModelInputResampler)>,
    mono_scratch: Vec<f32>,
}

#[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
impl StreamingBackendAdapter {
    pub(crate) fn format(&self) -> Option<AudioFormat> {
        self.input.as_ref().map(|(format, _)| *format)
    }

    pub(crate) fn reset(&mut self) {
        if let Some((_, converter)) = &mut self.input {
            converter.reset();
        }
        self.mono_scratch.clear();
    }

    /// Convert interleaved caller samples to mono and append resampled 16 kHz
    /// samples directly into `internal_out`, returning the caller frame count
    /// without per-callback heap allocations.
    pub(crate) fn input_into(
        &mut self,
        format: AudioFormat,
        samples: &[f32],
        internal_out: &mut Vec<f32>,
    ) -> Result<usize, EngineError> {
        let converter = match &mut self.input {
            Some((previous, converter)) if *previous == format => converter,
            slot => {
                let converter =
                    crate::streaming_resampler::ModelInputResampler::new(format.sample_rate)?;
                &mut slot.insert((format, converter)).1
            }
        };
        let channels = format.channels as usize;
        let frames = samples.len() / channels.max(1);
        if channels <= 1 {
            converter.process_into(samples, internal_out)?;
        } else {
            to_mono_into(format, samples, &mut self.mono_scratch);
            converter.process_into(&self.mono_scratch, internal_out)?;
        }
        Ok(frames)
    }

    #[cfg(feature = "tensorrt-rtx")]
    pub(crate) fn input(
        &mut self,
        format: AudioFormat,
        samples: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        let converter = match &mut self.input {
            Some((previous, converter)) if *previous == format => converter,
            slot => {
                let converter =
                    crate::streaming_resampler::ModelInputResampler::new(format.sample_rate)?;
                &mut slot.insert((format, converter)).1
            }
        };
        let mono = to_mono(format, samples);
        let internal = converter.process(&mono)?;
        Ok((mono, internal))
    }

    #[cfg(test)]
    pub(crate) fn output(mono: &[f32], channels: u16) -> Result<Vec<f32>, EngineError> {
        if mono.iter().any(|sample| !sample.is_finite()) {
            return Err(EngineError::BackendUnavailable(
                "inference produced non-finite audio".into(),
            ));
        }
        Ok(interleave(mono, channels))
    }

    pub(crate) fn output_owned(mono: Vec<f32>, channels: u16) -> Result<Vec<f32>, EngineError> {
        if mono.iter().any(|sample| !sample.is_finite()) {
            return Err(EngineError::BackendUnavailable(
                "inference produced non-finite audio".into(),
            ));
        }
        if channels <= 1 {
            Ok(mono)
        } else {
            Ok(interleave(&mono, channels))
        }
    }
}

#[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
fn to_mono_into(format: AudioFormat, samples: &[f32], out: &mut Vec<f32>) {
    let channels = format.channels as usize;
    out.clear();
    if channels == 1 {
        out.extend_from_slice(samples);
    } else if channels == 2 {
        out.reserve(samples.len() / 2);
        for &[l, r] in samples.as_chunks::<2>().0 {
            out.push((l + r) * 0.5);
        }
    } else {
        let inv = 1.0 / channels as f32;
        out.reserve(samples.len() / channels);
        for frame in samples.chunks_exact(channels) {
            out.push(frame.iter().sum::<f32>() * inv);
        }
    }
}

/// Convert an interleaved block to mono by averaging its channels.
pub(crate) fn to_mono(format: AudioFormat, samples: &[f32]) -> Vec<f32> {
    let channels = format.channels as usize;
    if channels == 1 {
        return samples.to_vec();
    }
    let inv = 1.0 / channels as f32;
    samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() * inv)
        .collect()
}

/// Restore a mono block to an interleaved output with the requested channel
/// count.  Every channel receives the same converted voice signal.
pub(crate) fn interleave(mono: &[f32], channels: u16) -> Vec<f32> {
    let channels = channels.max(1) as usize;
    if channels == 1 {
        return mono.to_vec();
    }
    let mut output = Vec::with_capacity(mono.len().saturating_mul(channels));
    for &sample in mono {
        output.extend(std::iter::repeat_n(sample, channels));
    }
    output
}

/// Crop or left-pad a converted waveform to exactly `frames` samples.
#[cfg_attr(not(feature = "tensorrt-rtx"), allow(dead_code))]
pub(crate) fn tail_with_length(samples: &[f32], frames: usize) -> Vec<f32> {
    if samples.len() >= frames {
        return samples[samples.len() - frames..].to_vec();
    }
    let mut output = vec![0.0; frames - samples.len()];
    output.extend_from_slice(samples);
    output
}

/// Apply the RVC RMS mix policy to a block after it has been converted back to
/// the public output sample rate.
#[cfg_attr(not(feature = "tensorrt-rtx"), allow(dead_code))]
pub(crate) fn apply_rms_mix(source: &[f32], output: &mut [f32], rate: f32) {
    if source.is_empty() || output.is_empty() || rate >= 1.0 {
        return;
    }
    let rate = rate.clamp(0.0, 1.0);
    let source_rms = rms(source).max(1e-6);
    let output_rms = rms(output).max(1e-6);
    let gain = (source_rms / output_rms).powf(1.0 - rate);
    for sample in output {
        *sample *= gain;
    }
}

#[cfg_attr(not(feature = "tensorrt-rtx"), allow(dead_code))]
fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32).sqrt()
}

/// A reusable fixed-size internal-rate window for neural backends.
///
/// The single pre-zeroed buffer starts filled with silence and shifts in place
/// as new blocks arrive, avoiding duplicate history + scratch storage.
pub(crate) struct StreamingWindow {
    target_samples: usize,
    buffer: Vec<f32>,
}

impl StreamingWindow {
    pub(crate) fn new(target_samples: usize) -> Result<Self, EngineError> {
        if target_samples == 0 {
            return Err(EngineError::InvalidConfig(
                "inference window length must be non-zero".into(),
            ));
        }
        Ok(Self {
            target_samples,
            buffer: vec![0.0; target_samples],
        })
    }

    pub(crate) fn target_samples(&self) -> usize {
        self.target_samples
    }

    pub(crate) fn reset(&mut self) {
        self.buffer.fill(0.0);
    }

    pub(crate) fn push(&mut self, samples: &[f32]) -> Result<&[f32], EngineError> {
        if samples.is_empty() {
            return Err(EngineError::InvalidInput(
                "resampled audio block is empty".into(),
            ));
        }
        if samples.len() > self.target_samples {
            return Err(EngineError::InvalidInput(format!(
                "audio block of {} internal samples exceeds inference window {}",
                samples.len(),
                self.target_samples
            )));
        }
        let shift = samples.len();
        self.buffer.copy_within(shift.., 0);
        self.buffer[self.target_samples - shift..].copy_from_slice(samples);
        Ok(&self.buffer)
    }
}

/// Buffers the public callback stream until the fixed realtime inference
/// block is available, and retains generated samples until the next callback
/// can consume them. Uses exact fractional error diffusion for non-integer
/// sample-rate ratios so `pending_output` never drifts or grows unboundedly.
#[derive(Default)]
pub(crate) struct RealtimeBufferState {
    pending_internal: Vec<f32>,
    pending_output: VecDeque<f32>,
    output_rate_rem: u64,
}

impl RealtimeBufferState {
    #[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
    pub(crate) fn pending_internal_mut(&mut self) -> &mut Vec<f32> {
        &mut self.pending_internal
    }

    #[cfg(test)]
    pub(crate) fn append_internal(&mut self, internal: &[f32]) {
        self.pending_internal.extend_from_slice(internal);
    }

    /// Remove one complete internal-rate inference block into caller scratch,
    /// avoiding a fresh `Vec` allocation per chunk.
    pub(crate) fn take_internal_chunk_into(
        &mut self,
        target_internal: usize,
        dst: &mut Vec<f32>,
    ) -> bool {
        if target_internal == 0 || self.pending_internal.len() < target_internal {
            return false;
        }
        dst.clear();
        dst.extend_from_slice(&self.pending_internal[..target_internal]);
        let remaining = self.pending_internal.len() - target_internal;
        if remaining > 0 {
            self.pending_internal.copy_within(target_internal.., 0);
        }
        self.pending_internal.truncate(remaining);
        true
    }

    /// Compute the exact output frame count for one `internal_len` 16 kHz block
    /// at `output_rate` with fractional error diffusion, preventing unbounded
    /// queue growth at non-integer ratios such as 44.1 kHz or 22.05 kHz.
    #[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
    pub(crate) fn next_output_frames(&mut self, internal_len: usize, output_rate: u32) -> usize {
        let num = internal_len as u64 * u64::from(output_rate) + self.output_rate_rem;
        let frames = (num / 16_000) as usize;
        self.output_rate_rem = num % 16_000;
        frames
    }

    pub(crate) fn append_output(&mut self, output: &[f32]) {
        self.pending_output.extend(output.iter().copied());
    }

    #[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
    pub(crate) fn append_silence(&mut self, frames: usize) {
        self.pending_output
            .resize(self.pending_output.len() + frames, 0.0);
    }

    /// Return exactly `frames` mono samples, zero-filling while warming up.
    #[cfg(test)]
    pub(crate) fn take_output(&mut self, frames: usize) -> Vec<f32> {
        let mut output = Vec::with_capacity(frames);
        let available = self.pending_output.len().min(frames);
        if available > 0 {
            let (front, back) = self.pending_output.as_slices();
            let take_front = front.len().min(available);
            output.extend_from_slice(&front[..take_front]);
            let take_back = available - take_front;
            if take_back > 0 {
                output.extend_from_slice(&back[..take_back]);
            }
            self.pending_output.drain(..available);
        }
        if available < frames {
            output.resize(frames, 0.0);
        }
        output
    }

    /// Validate finiteness and interleave `frames` directly into a single
    /// output `Vec<f32>` without allocating an intermediate mono buffer for
    /// stereo/multi-channel formats.
    #[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
    pub(crate) fn take_output_interleaved(
        &mut self,
        frames: usize,
        channels: u16,
    ) -> Result<Vec<f32>, EngineError> {
        let ch = channels.max(1) as usize;
        let total = frames.saturating_mul(ch);
        let mut output = Vec::with_capacity(total);
        let available = self.pending_output.len().min(frames);
        if available > 0 {
            let non_finite = {
                let (front, back) = self.pending_output.as_slices();
                let take_front = front.len().min(available);
                let take_back = available - take_front;
                let slices = [&front[..take_front], &back[..take_back]];
                let has_non_finite = slices
                    .iter()
                    .any(|slice| slice.iter().any(|s| !s.is_finite()));
                if !has_non_finite {
                    if ch == 1 {
                        for slice in slices {
                            output.extend_from_slice(slice);
                        }
                    } else if ch == 2 {
                        for slice in slices {
                            for &sample in slice {
                                output.push(sample);
                                output.push(sample);
                            }
                        }
                    } else {
                        for slice in slices {
                            for &sample in slice {
                                output.extend(std::iter::repeat_n(sample, ch));
                            }
                        }
                    }
                }
                has_non_finite
            };
            self.pending_output.drain(..available);
            if non_finite {
                return Err(EngineError::BackendUnavailable(
                    "inference produced non-finite audio".into(),
                ));
            }
        }
        if available < frames {
            output.resize(total, 0.0);
        }
        Ok(output)
    }

    #[cfg(test)]
    fn pending_internal_len(&self) -> usize {
        self.pending_internal.len()
    }

    #[cfg(test)]
    fn pending_output_len(&self) -> usize {
        self.pending_output.len()
    }

    pub(crate) fn reset(&mut self) {
        self.pending_internal.clear();
        self.pending_output.clear();
        self.output_rate_rem = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(feature = "cpu-graph", feature = "directml", feature = "tensorrt-rtx"))]
    #[test]
    fn native_outputs_reject_nonfinite_samples_before_interleaving() {
        for sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(StreamingBackendAdapter::output(&[0., sample], 2).is_err());
        }
        assert_eq!(
            StreamingBackendAdapter::output(&[0.25], 2).unwrap(),
            [0.25, 0.25]
        );
    }

    #[test]
    fn mono_and_interleave_preserve_frame_count() {
        let format = AudioFormat {
            sample_rate: 48_000,
            channels: 2,
        };
        let mono = to_mono(format, &[1.0, 3.0, -1.0, 1.0]);
        assert_eq!(mono, vec![2.0, 0.0]);
        assert_eq!(interleave(&mono, 2), vec![2.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn streaming_window_zero_pads_then_keeps_latest_context() {
        let mut window = StreamingWindow::new(4).unwrap();
        assert_eq!(window.push(&[1.0, 2.0]).unwrap(), &[0.0, 0.0, 1.0, 2.0]);
        assert_eq!(window.push(&[3.0, 4.0]).unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(window.push(&[5.0, 6.0]).unwrap(), &[3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn realtime_buffers_wait_for_a_complete_fixed_chunk() {
        let mut buffers = RealtimeBufferState::default();
        let mut chunk = Vec::new();
        for _ in 0..24 {
            buffers.append_internal(&[1.0; 160]);
            assert!(!buffers.take_internal_chunk_into(4_000, &mut chunk));
        }
        buffers.append_internal(&[1.0; 160]);
        assert!(
            buffers.take_internal_chunk_into(4_000, &mut chunk),
            "25 callbacks form one 4000-sample internal block"
        );
        assert_eq!(chunk.len(), 4_000);
        assert_eq!(buffers.pending_internal_len(), 0);
    }

    #[test]
    fn realtime_buffers_keep_a_partial_tail_until_the_next_chunk() {
        let mut buffers = RealtimeBufferState::default();
        let mut chunk = Vec::new();
        buffers.append_internal(&[1.0; 3_200]);
        assert!(!buffers.take_internal_chunk_into(4_000, &mut chunk));
        assert_eq!(buffers.pending_internal_len(), 3_200);
        buffers.append_internal(&[1.0; 800]);
        assert!(buffers.take_internal_chunk_into(4_000, &mut chunk));
        assert_eq!(buffers.pending_internal_len(), 0);
    }

    #[test]
    fn realtime_buffers_zero_fill_callbacks_and_reset_all_state() {
        let mut buffers = RealtimeBufferState::default();
        buffers.append_output(&[1.0, 2.0]);
        assert_eq!(buffers.take_output(4), vec![1.0, 2.0, 0.0, 0.0]);
        assert_eq!(buffers.pending_output_len(), 0);
        buffers.append_internal(&[1.0]);
        buffers.append_output(&[3.0]);
        buffers.reset();
        assert_eq!(buffers.pending_internal_len(), 0);
        assert_eq!(buffers.pending_output_len(), 0);
    }

    #[test]
    fn tail_crop_and_padding_are_deterministic() {
        assert_eq!(tail_with_length(&[1.0, 2.0, 3.0], 2), vec![2.0, 3.0]);
        assert_eq!(tail_with_length(&[1.0], 3), vec![0.0, 0.0, 1.0]);
    }
}
