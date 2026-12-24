//! Native DML execution with the shared streaming audio boundary.
use std::time::Instant;

use vocal_directml::{DirectMlControls, DirectMlPipeline, DirectMlSources, F0Config};
use vocal_types::{AudioChunk, AudioFormat, ConversionConfig, LatencyMetrics, ModelDescriptor};

use crate::{
    BackendKind, DirectMlEngineSpec, EngineError, EngineReloadConfig, InferenceEngine,
    audio_adapter::{
        RealtimeBufferState, StreamingBackendAdapter, StreamingOutputJoiner, StreamingWindow,
    },
    logging,
    state::{EngineLifecycle, EngineStatus},
    streaming_output::{RmsMixScratch, apply_realtime_dynamics_with_scratch},
};

pub use crate::audio_adapter::GraphStreamConfig as DirectMlStreamConfig;
impl DirectMlStreamConfig {
    fn validate(&self, pipeline: &DirectMlPipeline) -> Result<(), EngineError> {
        let required = self
            .chunk_samples_16k
            .checked_add(self.crossfade_samples_16k)
            .and_then(|n| n.checked_add(self.sola_search_samples_16k));
        let available = (pipeline.frames - pipeline.config().skip_head_frames) * 160;
        if let F0Config::Rolling {
            advance_samples, ..
        } = pipeline.config().f0
            && advance_samples != self.chunk_samples_16k
        {
            return Err(EngineError::InvalidConfig(
                "DML rolling F0 advance must equal the playback chunk".into(),
            ));
        }
        if self.chunk_samples_16k == 0
            || self.chunk_samples_16k > pipeline.config().window_samples
            || required.is_none_or(|n| n > available)
        {
            return Err(EngineError::InvalidConfig(
                "DML decoder tail must cover chunk + crossfade + SOLA".into(),
            ));
        }
        Ok(())
    }
}

pub struct DirectMlEngine {
    pipeline: DirectMlPipeline,
    stream: DirectMlStreamConfig,
    window: StreamingWindow,
    buffers: RealtimeBufferState,
    chunk_scratch: Vec<f32>,
    converted_scratch: Vec<f32>,
    joined_scratch: Vec<f32>,
    output_resampler: crate::streaming_resampler::ModelOutputResampler,
    rms_scratch: RmsMixScratch,
    joiner: StreamingOutputJoiner,
    warmup_remaining: usize,
    speaker: usize,
    adapter: StreamingBackendAdapter,
    status: EngineStatus,
    metrics: LatencyMetrics,
    last_gpu_ms: Option<f64>,
}

impl DirectMlEngine {
    pub fn from_spec(
        model: ModelDescriptor,
        spec: DirectMlEngineSpec,
    ) -> Result<Self, EngineError> {
        let mut sources = DirectMlSources::load(&spec.sources_path).map_err(backend_error)?;
        if let Some(id) = spec.adapter_id {
            sources.config.adapter_id = Some(id);
        }
        let stream = DirectMlStreamConfig::for_window(sources.config.window_samples);
        Self::from_sources(model, &sources, stream, spec.speaker_id)
    }

    pub fn from_sources(
        model: ModelDescriptor,
        sources: &DirectMlSources,
        stream: DirectMlStreamConfig,
        speaker: usize,
    ) -> Result<Self, EngineError> {
        model
            .validate()
            .map_err(|e| EngineError::InvalidConfig(e.to_string()))?;
        let inspection =
            vocal_model::inspect_model_artifact(&sources.synth).map_err(backend_error)?;
        let selected_version =
            vocal_model::RvcVersion::from_labels(&model.version, &model.architecture)
                .map_err(backend_error)?;
        let package_version = inspection.manifest.rvc_version().map_err(backend_error)?;
        if selected_version != package_version {
            return Err(EngineError::InvalidConfig(
                "DirectML Synth package and selected model disagree on RVC v1/v2 feature contract"
                    .into(),
            ));
        }
        if inspection.manifest.id != model.id
            || inspection.manifest.sample_rate != model.sample_rate
        {
            return Err(EngineError::InvalidConfig(
                "DML Synth package does not match selected model".into(),
            ));
        }
        let pipeline = DirectMlPipeline::from_sources(sources).map_err(backend_error)?;
        if speaker >= pipeline.speakers {
            return Err(EngineError::InvalidConfig(
                "DML speaker ID out of range".into(),
            ));
        }
        stream.validate(&pipeline)?;
        let window = StreamingWindow::new(pipeline.config().window_samples)?;
        let warmup_remaining = if stream.warmup {
            pipeline
                .config()
                .window_samples
                .div_ceil(stream.chunk_samples_16k)
                + 1
        } else {
            0
        };
        let joiner = StreamingOutputJoiner::new(
            16000,
            stream.crossfade_samples_16k,
            stream.sola_search_samples_16k,
        );
        let chunk_capacity = stream.chunk_samples_16k;
        Ok(Self {
            pipeline,
            stream,
            window,
            buffers: RealtimeBufferState::default(),
            chunk_scratch: Vec::with_capacity(chunk_capacity),
            converted_scratch: Vec::new(),
            joined_scratch: Vec::new(),
            output_resampler: crate::streaming_resampler::ModelOutputResampler::default(),
            rms_scratch: RmsMixScratch::default(),
            joiner,
            warmup_remaining,
            speaker,
            adapter: StreamingBackendAdapter::default(),
            metrics: LatencyMetrics::default(),
            status: EngineStatus {
                state: EngineLifecycle::Ready,
                ..Default::default()
            },
            last_gpu_ms: None,
        })
    }

    pub fn last_gpu_ms(&self) -> Option<f64> {
        self.last_gpu_ms
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        self.pipeline.reset().map_err(backend_error)?;
        self.window.reset();
        self.buffers.reset();
        self.joiner.reset();
        self.rms_scratch.reset();
        self.warmup_remaining = if self.stream.warmup {
            self.window
                .target_samples()
                .div_ceil(self.stream.chunk_samples_16k)
                + 1
        } else {
            0
        };
        self.last_gpu_ms = None;
        self.adapter.reset();

        self.status.ready();
        Ok(())
    }

    fn infer(
        &mut self,
        format: AudioFormat,
        internal: &[f32],
        frames: usize,
        config: ConversionConfig,
    ) -> Result<(), EngineError> {
        let wave = self.window.push(internal)?;
        self.pipeline.note_streaming_advance_samples(internal.len());
        let controls = DirectMlControls {
            speaker_id: self.speaker,
            pitch_semitones: config.pitch_semitones,
            auto_pitch: config.auto_pitch,
            index_ratio: config.index_ratio,
            protect: config.protect,
            valid_frames: self.pipeline.frames,
        };
        let result = self
            .pipeline
            .process(wave, &controls)
            .map_err(backend_error)?;
        self.last_gpu_ms = Some(result.gpu_ms);
        if self.warmup_remaining > 0 {
            self.pipeline.recycle_audio(result.audio);
            self.warmup_remaining -= 1;
            self.buffers.append_silence(frames);
            return Ok(());
        }
        let decoded_len = result.audio.len();
        let resample_result = self.output_resampler.resample_into(
            &result.audio,
            self.pipeline.sample_rate,
            format.sample_rate,
            &mut self.converted_scratch,
        );
        self.pipeline.recycle_audio(result.audio);
        resample_result?;
        let needed = self.joiner.required_samples(frames);
        if self.converted_scratch.len() < needed {
            return Err(EngineError::BackendUnavailable(format!(
                "DML output {} is shorter than streaming tail {needed}",
                self.converted_scratch.len()
            )));
        }
        apply_realtime_dynamics_with_scratch(
            wave,
            decoded_len,
            self.pipeline.sample_rate,
            internal.len(),
            &mut self.converted_scratch,
            format.sample_rate,
            config.rms_mix_rate,
            config.response_threshold_db,
            &mut self.rms_scratch,
        );
        self.joiner
            .process_into(&self.converted_scratch, frames, &mut self.joined_scratch);
        self.buffers.append_output(&self.joined_scratch);
        Ok(())
    }

    fn process_block(
        &mut self,
        format: AudioFormat,
        samples: &[f32],
        _sequence: u64,
        config: ConversionConfig,
        output: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        crate::validate_audio_samples(format, samples)?;
        self.validate_config(config)?;
        let started = Instant::now();
        if self.adapter.format().is_some_and(|old| old != format) {
            self.reset()?;
        }
        if self.adapter.format() != Some(format) || self.joiner.sample_rate() != format.sample_rate
        {
            self.joiner = StreamingOutputJoiner::new(
                format.sample_rate,
                self.stream.crossfade_samples_16k,
                self.stream.sola_search_samples_16k,
            );
        }
        let input_frames =
            self.adapter
                .input_into(format, samples, self.buffers.pending_internal_mut())?;
        let chunk_16k = self.stream.chunk_samples_16k;
        while self
            .buffers
            .take_internal_chunk_into(chunk_16k, &mut self.chunk_scratch)
        {
            let frames = self
                .buffers
                .next_output_frames(self.chunk_scratch.len(), format.sample_rate);
            let chunk = std::mem::take(&mut self.chunk_scratch);
            let outcome = self.infer(format, &chunk, frames, config);
            self.chunk_scratch = chunk;
            outcome?;
        }
        self.buffers
            .take_output_interleaved(input_frames, format.channels, output)?;
        let output_frames = input_frames as u64;
        self.metrics.input_frames += input_frames as u64;
        self.metrics.output_frames += output_frames;
        self.metrics.processing_micros += started.elapsed().as_micros() as u64;
        Ok(())
    }
}

impl InferenceEngine for DirectMlEngine {
    fn preferred_batch_frames(&self, format: AudioFormat) -> usize {
        crate::pipeline::resampled_len(self.stream.chunk_samples_16k, 16_000, format.sample_rate)
    }

    fn reset_stream(&mut self) -> Result<(), EngineError> {
        self.reset()
    }

    fn recalibrate_pitch(&mut self) -> Result<(), EngineError> {
        let pending_samples = self
            .buffers
            .pending_internal_len()
            .saturating_add(self.adapter.history_samples_16k());
        self.pipeline
            .reset_pitch_matching_with_pending_samples(pending_samples);
        Ok(())
    }

    fn validate_config(&self, config: ConversionConfig) -> Result<(), EngineError> {
        crate::validate_conversion(config)?;
        if config.index_ratio > 0. && !self.pipeline.has_retrieval_index() {
            return Err(EngineError::InvalidConfig(
                "DML sources must enable retrieval for a nonzero index ratio".into(),
            ));
        }
        Ok(())
    }

    fn supports_retrieval_ratio(&self) -> bool {
        self.pipeline.has_retrieval_index()
    }

    fn prepare_reload_config(
        &mut self,
        config: EngineReloadConfig,
    ) -> Result<Box<dyn crate::PreparedEngineReload + '_>, EngineError> {
        if config.backend != BackendKind::DirectMl || config.tensorrt.is_some() {
            return Err(EngineError::InvalidConfig(
                "DML backend changes require engine replacement".into(),
            ));
        }
        Ok(crate::reload::prepared_reload(|| {}))
    }
    fn process(
        &mut self,
        input: &AudioChunk,
        config: ConversionConfig,
    ) -> Result<AudioChunk, EngineError> {
        self.process_samples(input.format, &input.samples, input.sequence, config)
    }
    fn process_samples(
        &mut self,
        format: AudioFormat,
        samples: &[f32],
        sequence: u64,
        config: ConversionConfig,
    ) -> Result<AudioChunk, EngineError> {
        let mut output = Vec::new();
        self.process_samples_into(format, samples, sequence, config, &mut output)?;
        Ok(AudioChunk {
            format,
            samples: output,
            sequence,
        })
    }

    fn process_samples_into(
        &mut self,
        format: AudioFormat,
        samples: &[f32],
        sequence: u64,
        config: ConversionConfig,
        output: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        self.status
            .begin()
            .map_err(|e| EngineError::InvalidState(e.into()))?;
        match self.process_block(format, samples, sequence, config, output) {
            Ok(output) => {
                self.status.success();
                Ok(output)
            }
            Err(error) => {
                self.status.failure(error.to_string());
                logging::failed(&error);
                Err(error)
            }
        }
    }
    fn metrics(&self) -> LatencyMetrics {
        self.metrics
    }
    fn status(&self) -> EngineStatus {
        self.status.clone()
    }
}

fn backend_error(error: impl std::fmt::Display) -> EngineError {
    EngineError::BackendUnavailable(format!("DirectML: {error}"))
}
