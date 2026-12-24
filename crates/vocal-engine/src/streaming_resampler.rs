//! Audio rate conversion helpers for neural engine boundaries:
//! - [`ModelInputResampler`]: stateful anti-aliased conversion to 16 kHz.
//! - [`ModelOutputResampler`]: stateless zero-delay polyphase sinc conversion
//!   for overlapping decoder revisions before SOLA crossfading.
use vocal_audio::{BlockSincResampler, StreamingFormatConverter};
use vocal_types::AudioFormat;

use crate::EngineError;

#[derive(Default)]
pub(crate) struct ModelOutputResampler {
    resampler: Option<BlockSincResampler>,
}

impl ModelOutputResampler {
    pub(crate) fn resample_into(
        &mut self,
        input: &[f32],
        input_rate: u32,
        output_rate: u32,
        output: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        if input.is_empty() || input_rate == output_rate {
            output.clear();
            output.extend_from_slice(input);
            return Ok(());
        }
        let needs_rebuild = self
            .resampler
            .as_ref()
            .is_none_or(|r| r.input_rate() != input_rate || r.output_rate() != output_rate);
        if needs_rebuild {
            let built = BlockSincResampler::new(input_rate, output_rate)
                .map_err(|error| EngineError::InvalidInput(error.to_string()))?;
            self.resampler = Some(built);
        }
        self.resampler
            .as_mut()
            .expect("output resampler initialized")
            .process_into(input, output);
        Ok(())
    }
}

pub(crate) struct ModelInputResampler {
    sample_rate: u32,
    converter: StreamingFormatConverter,
    scratch: Vec<f32>,
    max_frames: usize,
}

impl ModelInputResampler {
    pub(crate) fn new(sample_rate: u32) -> Result<Self, EngineError> {
        // Process large caller blocks in bounded sub-blocks without resetting
        // the filter or rounding each sub-block's fractional frame count.
        let max_frames = sample_rate.div_ceil(4) as usize;
        let converter = StreamingFormatConverter::new(
            AudioFormat {
                sample_rate,
                channels: 1,
            },
            AudioFormat::MONO_16K,
            max_frames,
        )
        .map_err(|error| EngineError::InvalidInput(error.to_string()))?;
        let scratch = Vec::with_capacity(converter.output_capacity_samples());
        Ok(Self {
            sample_rate,
            converter,
            scratch,
            max_frames,
        })
    }

    pub(crate) fn history_samples_16k(&self) -> usize {
        let hist = self.converter.input_history_frames();
        if hist == 0 {
            0
        } else {
            (hist as u64 * 16_000).div_ceil(u64::from(self.sample_rate.max(1))) as usize
        }
    }

    pub(crate) fn reset(&mut self) {
        self.converter.reset();
        self.scratch.clear();
    }

    pub(crate) fn process_into(
        &mut self,
        mono: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        for chunk in mono.chunks(self.max_frames) {
            self.converter
                .process(chunk, &mut self.scratch)
                .map_err(|error| EngineError::InvalidInput(error.to_string()))?;
            output.extend_from_slice(&self.scratch);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn process(&mut self, mono: &[f32]) -> Result<Vec<f32>, EngineError> {
        let mut output = Vec::new();
        self.process_into(mono, &mut output)?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_aliases_and_preserves_phase_across_callbacks() {
        let wave = (0..48_000)
            .map(|i| (std::f32::consts::TAU * 12_000. * i as f32 / 48_000.).sin())
            .collect::<Vec<_>>();
        let mut small = ModelInputResampler::new(48_000).unwrap();
        let mut blocked = Vec::new();
        for chunk in wave.chunks(479) {
            blocked.extend(small.process(chunk).unwrap());
        }
        let whole = ModelInputResampler::new(48_000)
            .unwrap()
            .process(&wave)
            .unwrap();
        assert_eq!(blocked, whole);
        assert_eq!(whole.len(), 16_000);
        let rms =
            (whole[100..].iter().map(|s| s * s).sum::<f32>() / (whole.len() - 100) as f32).sqrt();
        assert!(rms < 0.001, "aliased 12 kHz energy: {rms}");
    }

    #[test]
    fn output_resampler_matches_pipeline_length_and_reuses_buffers() {
        let mut resampler = ModelOutputResampler::default();
        let input = vec![0.25_f32; 12_400]; // 310 ms @ 40 kHz
        let mut out = Vec::new();
        resampler
            .resample_into(&input, 40_000, 48_000, &mut out)
            .unwrap();
        assert_eq!(
            out.len(),
            crate::pipeline::resampled_len(input.len(), 40_000, 48_000)
        );
        let cap_before = out.capacity();
        let ptr_before = out.as_ptr();
        resampler
            .resample_into(&input, 40_000, 48_000, &mut out)
            .unwrap();
        assert_eq!(out.capacity(), cap_before);
        assert_eq!(out.as_ptr(), ptr_before);
        assert!(out.iter().all(|&s| (s - 0.25).abs() < 1e-5));
    }
}
