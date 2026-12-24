//! Actual CPU graph engine using the common resampling, chunk and SOLA boundary.
use crate::{
    CpuEngineSpec, EngineError, EngineLifecycle, EngineStatus, InferenceEngine,
    audio_adapter::{
        RealtimeBufferState, StreamingBackendAdapter, StreamingOutputJoiner, StreamingWindow,
    },
};
use std::time::Instant;
use vocal_cpu::{CpuConfig, CpuF0Config, CpuPipeline, CpuQuantization, CpuSources};
use vocal_types::{AudioChunk, AudioFormat, ConversionConfig, LatencyMetrics, ModelDescriptor};

pub use crate::audio_adapter::GraphStreamConfig as CpuStreamConfig;

pub struct CpuEngine {
    pipeline: CpuPipeline,
    stream: CpuStreamConfig,
    window: StreamingWindow,
    buffers: RealtimeBufferState,
    chunk_scratch: Vec<f32>,
    converted_scratch: Vec<f32>,
    joined_scratch: Vec<f32>,
    output_resampler: crate::streaming_resampler::ModelOutputResampler,
    rms_scratch: crate::streaming_output::RmsMixScratch,
    joiner: StreamingOutputJoiner,
    speaker: usize,
    warmup: usize,
    adapter: StreamingBackendAdapter,
    status: EngineStatus,
    metrics: LatencyMetrics,
}
fn cpu_error(e: impl std::fmt::Display) -> EngineError {
    EngineError::BackendUnavailable(format!("CPU graph: {e}"))
}
impl CpuEngine {
    pub fn from_spec(model: ModelDescriptor, spec: CpuEngineSpec) -> Result<Self, EngineError> {
        spec.execution.validate()?;
        let window_samples = spec.window_samples;
        if !matches!(window_samples, 11200 | 44960) {
            return Err(EngineError::InvalidConfig(
                "CPU streaming window must be 11200 or 44960 samples".into(),
            ));
        }
        let config = CpuConfig {
            threads: spec.execution.resolved_threads(),
            spin_wait_us: spec.execution.spin_wait_us,
            pin_to_performance_cores: spec.execution.pin_to_performance_cores,
            profile: spec.execution.profile,
            window_samples,
            skip_head_frames: if window_samples == 44960 { 250 } else { 8 },
            f0: if window_samples == 44960 {
                CpuF0Config::rvc_realtime()
            } else {
                // The 8192-sample chunk is not an integral RMVPE hop advance.
                CpuF0Config::FullWindow
            },
            ..CpuConfig::default()
        };
        Self::from_sources(
            model,
            &CpuSources {
                synth: spec.synth,
                hubert: spec.hubert,
                rmvpe: spec.rmvpe,
            },
            config,
            CpuStreamConfig::for_window(window_samples),
            spec.speaker_id,
        )
    }
    pub fn from_sources(
        model: ModelDescriptor,
        sources: &CpuSources,
        config: CpuConfig,
        stream: CpuStreamConfig,
        speaker: usize,
    ) -> Result<Self, EngineError> {
        Self::from_sources_impl(model, sources, config, stream, speaker, None)
    }
    /// Explicit, calibrated precision recipe. Calibration must belong to these
    /// models and graph settings; ordinary backend dispatch stays FP32.
    pub fn from_sources_quantized(
        model: ModelDescriptor,
        sources: &CpuSources,
        config: CpuConfig,
        stream: CpuStreamConfig,
        speaker: usize,
        recipe: &CpuQuantization,
    ) -> Result<Self, EngineError> {
        Self::from_sources_impl(model, sources, config, stream, speaker, Some(recipe))
    }
    fn from_sources_impl(
        model: ModelDescriptor,
        sources: &CpuSources,
        config: CpuConfig,
        stream: CpuStreamConfig,
        speaker: usize,
        recipe: Option<&CpuQuantization>,
    ) -> Result<Self, EngineError> {
        if let CpuF0Config::Rolling {
            advance_samples, ..
        } = config.f0
            && advance_samples != stream.chunk_samples_16k
        {
            return Err(EngineError::InvalidConfig(
                "CPU rolling F0 advance must equal the playback chunk".into(),
            ));
        }
        model
            .validate()
            .map_err(|e| EngineError::InvalidConfig(e.to_string()))?;
        let (manifest, _metadata, c) =
            vocal_model::read_rvc_synth_header(&sources.synth).map_err(cpu_error)?;
        let selected_version =
            vocal_model::RvcVersion::from_labels(&model.version, &model.architecture)
                .map_err(cpu_error)?;
        let package_version = manifest.rvc_version().map_err(cpu_error)?;
        if selected_version != package_version
            || c.feature_width as usize != selected_version.feature_width()
        {
            return Err(EngineError::InvalidConfig(
                "CPU Synth package and selected model disagree on RVC v1/v2 feature contract"
                    .into(),
            ));
        }
        if manifest.id != model.id
            || c.sample_rate != model.sample_rate
            || speaker >= c.speakers as usize
        {
            return Err(EngineError::InvalidConfig(
                "CPU graph sources or speaker do not match the selected model".into(),
            ));
        }
        let pipeline = match recipe {
            Some(recipe) => CpuPipeline::from_sources_quantized(sources, config, recipe),
            None => CpuPipeline::from_sources(sources, config),
        }
        .map_err(cpu_error)?;
        let tail = (pipeline.frames - pipeline.config.skip_head_frames) * 160;
        let required = stream
            .chunk_samples_16k
            .checked_add(stream.crossfade_samples_16k)
            .and_then(|n| n.checked_add(stream.sola_search_samples_16k));
        if stream.chunk_samples_16k == 0
            || required.is_none_or(|n| n > tail)
            || !pipeline.config.append_hubert_frame
        {
            return Err(EngineError::InvalidConfig(
                "CPU realtime tail must cover chunk + crossfade + SOLA".into(),
            ));
        }
        let warmup = if stream.warmup {
            pipeline
                .config
                .window_samples
                .div_ceil(stream.chunk_samples_16k)
                + 1
        } else {
            0
        };
        let chunk_capacity = stream.chunk_samples_16k;
        Ok(Self {
            window: StreamingWindow::new(pipeline.config.window_samples)?,
            joiner: StreamingOutputJoiner::new(
                16000,
                stream.crossfade_samples_16k,
                stream.sola_search_samples_16k,
            ),
            pipeline,
            stream,
            speaker,
            warmup,
            buffers: RealtimeBufferState::default(),
            chunk_scratch: Vec::with_capacity(chunk_capacity),
            converted_scratch: Vec::new(),
            joined_scratch: Vec::new(),
            output_resampler: crate::streaming_resampler::ModelOutputResampler::default(),
            rms_scratch: crate::streaming_output::RmsMixScratch::default(),
            adapter: StreamingBackendAdapter::default(),
            status: EngineStatus {
                state: EngineLifecycle::Ready,
                ..EngineStatus::default()
            },
            metrics: LatencyMetrics::default(),
        })
    }
    fn block(
        &mut self,
        format: AudioFormat,
        samples: &[f32],
        _sequence: u64,
        conversion: ConversionConfig,
        output: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        crate::validate_audio_samples(format, samples)?;
        self.validate_config(conversion)?;
        let start = Instant::now();
        if self.adapter.format().is_some_and(|old| old != format) {
            self.reset_stream()?;
        }
        if self.adapter.format() != Some(format) {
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
            let source_chunk = self
                .buffers
                .next_output_frames(self.chunk_scratch.len(), format.sample_rate);
            let wave = self.window.push(&self.chunk_scratch)?;
            self.pipeline
                .note_streaming_advance_samples(self.chunk_scratch.len());
            let result = self
                .pipeline
                .process(wave, conversion, self.speaker, false)
                .map_err(cpu_error)?;
            if self.pipeline.config.profile && tracing::enabled!(tracing::Level::INFO) {
                tracing::debug!(
                    hubert_ms = result.feature_ms,
                    rmvpe_ms = result.pitch_ms,
                    synth_ms = result.synth_ms,
                    total_ms = result.total_ms,
                    "CPU realtime stages"
                );
                let mut timings = result.timings;
                if timings.len() > 10 {
                    timings.select_nth_unstable_by(10, |a, b| b.ms.total_cmp(&a.ms));
                    timings.truncate(10);
                }
                timings.sort_unstable_by(|a, b| b.ms.total_cmp(&a.ms));
                for node in timings {
                    tracing::info!(stage = %node.stage, operator = %node.operator, name = %node.name, ms = node.ms, "CPU slow operator");
                }
            }
            if self.warmup > 0 {
                self.pipeline.recycle_audio(result.audio);
                self.warmup -= 1;
                self.buffers.append_silence(source_chunk);
            } else {
                let decoded_len = result.audio.len();
                let resample_result = self.output_resampler.resample_into(
                    &result.audio,
                    self.pipeline.sample_rate,
                    format.sample_rate,
                    &mut self.converted_scratch,
                );
                self.pipeline.recycle_audio(result.audio);
                resample_result?;
                if self.converted_scratch.len() < self.joiner.required_samples(source_chunk) {
                    return Err(EngineError::InvalidState(
                        "CPU decoder output is shorter than streaming tail".into(),
                    ));
                }
                crate::streaming_output::apply_realtime_dynamics_with_scratch(
                    wave,
                    decoded_len,
                    self.pipeline.sample_rate,
                    self.chunk_scratch.len(),
                    &mut self.converted_scratch,
                    format.sample_rate,
                    conversion.rms_mix_rate,
                    conversion.response_threshold_db,
                    &mut self.rms_scratch,
                );
                self.joiner.process_into(
                    &self.converted_scratch,
                    source_chunk,
                    &mut self.joined_scratch,
                );
                self.buffers.append_output(&self.joined_scratch);
            }
        }
        self.buffers
            .take_output_interleaved(input_frames, format.channels, output)?;
        let output_frames = input_frames as u64;
        self.metrics.input_frames += input_frames as u64;
        self.metrics.output_frames += output_frames;
        self.metrics.processing_micros += start.elapsed().as_micros() as u64;
        Ok(())
    }
}
impl InferenceEngine for CpuEngine {
    fn preferred_batch_frames(&self, format: AudioFormat) -> usize {
        crate::pipeline::resampled_len(self.stream.chunk_samples_16k, 16000, format.sample_rate)
    }
    fn reset_stream(&mut self) -> Result<(), EngineError> {
        self.pipeline.reset_stream();
        self.window.reset();
        self.buffers.reset();
        self.joiner.reset();
        self.rms_scratch.reset();

        self.adapter.reset();
        self.warmup = if self.stream.warmup {
            self.pipeline
                .config
                .window_samples
                .div_ceil(self.stream.chunk_samples_16k)
                + 1
        } else {
            0
        };
        self.status.ready();
        Ok(())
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
    fn validate_config(&self, conversion: ConversionConfig) -> Result<(), EngineError> {
        crate::validate_conversion(conversion)?;
        if conversion.index_ratio > 0. && !self.pipeline.has_retrieval_index() {
            return Err(EngineError::InvalidConfig(
                "CPU retrieval requested without an index".into(),
            ));
        }
        Ok(())
    }
    fn supports_retrieval_ratio(&self) -> bool {
        self.pipeline.has_retrieval_index()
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
        let result = self.block(format, samples, sequence, config, output);
        match &result {
            Ok(_) => self.status.success(),
            Err(e) => self.status.failure(e.to_string()),
        };
        result
    }
    fn metrics(&self) -> LatencyMetrics {
        self.metrics
    }
    fn status(&self) -> EngineStatus {
        self.status.clone()
    }
}
