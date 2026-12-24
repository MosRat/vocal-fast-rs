//! Concrete [`InferenceEngine`] adapter for the native TensorRT-RTX pipeline.
//!
//! `vocal-tensorrt` owns CUDA streams, device allocations, TensorRT contexts,
//! and graph replay.  This module owns only the application boundary: loading
//! the VFRM schema and pipeline manifest, converting interleaved audio to the
//! fixed internal window, and restoring the caller's format and duration.

use std::borrow::Cow;
use std::time::Instant;
use std::{
    fs,
    path::{Path, PathBuf},
};

use vocal_model::{ModelPackage, RetrievalIndex, RvcSynthConfig, read_rvc_synth_header};
use vocal_types::{AudioChunk, AudioFormat, ConversionConfig, LatencyMetrics, ModelDescriptor};

use crate::{
    EngineError, EngineReloadConfig, InferenceEngine,
    audio_adapter::{
        RealtimeBufferState, StreamingBackendAdapter, StreamingOutputJoiner, StreamingWindow,
        tail_into,
    },
    config::{TensorRtEngineSpec, TensorRtReloadConfig},
    logging,
    state::{EngineLifecycle, EngineStatus},
    streaming_output::{RmsMixScratch, apply_realtime_dynamics_with_scratch},
};

use vocal_tensorrt::{
    DiagnosticsConfig, PipelineRuntimeConfig, RvcRealtimeConfig, RvcTrtPipeline,
    RvcTrtPipelineArtifacts, TensorRtConfig,
};

/// Runtime-owned TensorRT backend configuration.  Build options stay in the
/// serialized pipeline manifest; this object controls execution policy and
/// the selected profile window.
#[derive(Clone, Debug)]
pub struct TensorRtBackendConfig {
    pub artifacts_path: std::path::PathBuf,
    pub model_package_path: std::path::PathBuf,
    pub speaker_id: i32,
    pub window_samples: Option<usize>,
    pub runtime: PipelineRuntimeConfig,
    pub diagnostics: DiagnosticsConfig,
}

impl TensorRtBackendConfig {
    pub fn from_spec(spec: TensorRtEngineSpec) -> Result<Self, EngineError> {
        let config = TensorRtConfig::from_env().map_err(config_error)?;
        Ok(Self {
            artifacts_path: spec.artifacts_path,
            model_package_path: spec.model_package_path,
            speaker_id: spec.speaker_id,
            window_samples: spec.window_samples,
            runtime: config.runtime,
            diagnostics: config.diagnostics,
        })
    }

    pub fn with_runtime(
        spec: TensorRtEngineSpec,
        runtime: PipelineRuntimeConfig,
        diagnostics: DiagnosticsConfig,
    ) -> Self {
        Self {
            artifacts_path: spec.artifacts_path,
            model_package_path: spec.model_package_path,
            speaker_id: spec.speaker_id,
            window_samples: spec.window_samples,
            runtime,
            diagnostics,
        }
    }

    pub fn for_package(
        artifacts_path: impl Into<std::path::PathBuf>,
        speaker_id: i32,
        window_samples: Option<usize>,
        runtime: PipelineRuntimeConfig,
        diagnostics: DiagnosticsConfig,
    ) -> Self {
        Self {
            artifacts_path: artifacts_path.into(),
            model_package_path: std::path::PathBuf::new(),
            speaker_id,
            window_samples,
            runtime,
            diagnostics,
        }
    }
}

enum RetrievalReloadSource {
    None,
    /// Reload FAISS index directly from disk only when an idle pipeline reload
    /// occurs, avoiding 150-600 MiB of permanent steady-state host RAM retention.
    VfrmPath(PathBuf),
    /// Fallback for synthetic in-memory packages constructed without a file path.
    InMemory(RetrievalIndex),
}

/// A streaming engine backed by HuBERT, RMVPE, the native frontend, and the
/// native Synth graph.  All CUDA state remains inside `RvcTrtPipeline`; this
/// type is `Send` and can be moved into the runtime's worker thread.
pub struct TensorRtEngine {
    dump_directory: Option<PathBuf>,
    pipeline: RvcTrtPipeline,
    retrieval_source: RetrievalReloadSource,
    window: StreamingWindow,
    synth_config: RvcSynthConfig,
    model_sample_rate: u32,
    speaker_id: i32,
    metrics: LatencyMetrics,
    status: EngineStatus,
    last_timings: Option<vocal_tensorrt::RvcTrtTimings>,
    output_joiner: StreamingOutputJoiner,
    realtime_config: RvcRealtimeConfig,
    stream_config: RvcRealtimeConfig,
    realtime_buffers: RealtimeBufferState,
    chunk_scratch: Vec<f32>,
    converted_scratch: Vec<f32>,
    joined_scratch: Vec<f32>,
    output_resampler: crate::streaming_resampler::ModelOutputResampler,
    rms_scratch: RmsMixScratch,
    adapter: StreamingBackendAdapter,
}

impl TensorRtEngine {
    pub fn from_spec(
        model: ModelDescriptor,
        spec: TensorRtEngineSpec,
    ) -> Result<Self, EngineError> {
        let config = TensorRtBackendConfig::from_spec(spec)?;
        Self::from_backend_config(model, config)
    }

    pub fn from_backend_config(
        model: ModelDescriptor,
        backend: TensorRtBackendConfig,
    ) -> Result<Self, EngineError> {
        model
            .validate()
            .map_err(|error| EngineError::InvalidConfig(error.to_string()))?;
        let artifacts = read_artifacts(&backend.artifacts_path)?;
        // Read only the VFRM directory header + FAISS retrieval tensor so
        // cached TensorRT plans never deserialize 200+ MiB of Synth weights.
        let (manifest, _metadata, synth_config) =
            read_rvc_synth_header(&backend.model_package_path)
                .map_err(|error| backend_error("validate VFRM Synth header", error))?;
        let selected_version =
            vocal_model::RvcVersion::from_labels(&model.version, &model.architecture)
                .map_err(|error| EngineError::InvalidConfig(error.to_string()))?;
        let package_version = manifest
            .rvc_version()
            .map_err(|error| backend_error("validate VFRM RVC version", error))?;
        if selected_version != package_version || selected_version != artifacts.rvc_version {
            return Err(EngineError::InvalidConfig(
                "TensorRT artifacts, Synth package, and selected model disagree on RVC v1/v2 feature contract".into(),
            ));
        }
        if manifest.id != model.id {
            return Err(EngineError::InvalidConfig(format!(
                "VFRM package id {} does not match selected model {}",
                manifest.id, model.id
            )));
        }
        if synth_config.sample_rate != model.sample_rate {
            return Err(EngineError::InvalidConfig(format!(
                "Synth sample rate {} does not match model descriptor {}",
                synth_config.sample_rate, model.sample_rate
            )));
        }
        let retrieval = RetrievalIndex::from_vfrm_path(&backend.model_package_path)
            .map_err(|error| backend_error("load FAISS retrieval index", error))?;
        let retrieval_source = if retrieval.is_some() {
            RetrievalReloadSource::VfrmPath(backend.model_package_path.clone())
        } else {
            RetrievalReloadSource::None
        };
        Self::finish_init(
            model,
            synth_config,
            artifacts,
            backend,
            retrieval,
            retrieval_source,
        )
    }

    /// Construct from a package already owned by the runtime model loader.
    /// This avoids parsing a second copy when a manifest directory was loaded
    /// into memory and also keeps the model cache and TensorRT plan handoff in
    /// one ownership path.
    pub fn from_package(
        model: ModelDescriptor,
        package: &ModelPackage,
        backend: TensorRtBackendConfig,
    ) -> Result<Self, EngineError> {
        let artifacts = read_artifacts(&backend.artifacts_path)?;
        let synth_config = package
            .validate_rvc_synth()
            .map_err(|error| backend_error("validate VFRM Synth package", error))?;
        let selected_version =
            vocal_model::RvcVersion::from_labels(&model.version, &model.architecture)
                .map_err(|error| EngineError::InvalidConfig(error.to_string()))?;
        let package_version = package
            .manifest
            .rvc_version()
            .map_err(|error| backend_error("validate VFRM RVC version", error))?;
        if selected_version != package_version || selected_version != artifacts.rvc_version {
            return Err(EngineError::InvalidConfig(
                "TensorRT artifacts, Synth package, and selected model disagree on RVC v1/v2 feature contract".into(),
            ));
        }
        if package.manifest.id != model.id {
            return Err(EngineError::InvalidConfig(format!(
                "VFRM package id {} does not match selected model {}",
                package.manifest.id, model.id
            )));
        }
        if synth_config.sample_rate != model.sample_rate {
            return Err(EngineError::InvalidConfig(format!(
                "Synth sample rate {} does not match model descriptor {}",
                synth_config.sample_rate, model.sample_rate
            )));
        }
        let retrieval = RetrievalIndex::from_package(package)
            .map_err(|error| backend_error("load FAISS retrieval index", error))?;
        let retrieval_source = if retrieval.is_none() {
            RetrievalReloadSource::None
        } else if !backend.model_package_path.as_os_str().is_empty() {
            RetrievalReloadSource::VfrmPath(backend.model_package_path.clone())
        } else {
            RetrievalReloadSource::InMemory(retrieval.clone().unwrap())
        };
        Self::finish_init(
            model,
            synth_config,
            artifacts,
            backend,
            retrieval,
            retrieval_source,
        )
    }

    fn finish_init(
        model: ModelDescriptor,
        synth_config: RvcSynthConfig,
        artifacts: RvcTrtPipelineArtifacts,
        backend: TensorRtBackendConfig,
        retrieval: Option<RetrievalIndex>,
        retrieval_source: RetrievalReloadSource,
    ) -> Result<Self, EngineError> {
        validate_speaker(backend.speaker_id, &synth_config)?;
        let window_samples = backend
            .window_samples
            .unwrap_or_else(|| artifacts.profile.opt_samples.max(1) as usize);
        validate_window(&artifacts, window_samples)?;
        let pipeline = load_pipeline(&artifacts, &synth_config, &backend, retrieval.as_ref())?;
        // GPU now owns the retrieval vectors; drop host copy immediately.
        drop(retrieval);
        let window = StreamingWindow::new(window_samples)?;
        let realtime_config = artifacts.profile.resolved_realtime_config(window_samples);
        Ok(Self {
            pipeline,
            retrieval_source,
            window,
            synth_config,
            model_sample_rate: model.sample_rate,
            speaker_id: backend.speaker_id,
            metrics: LatencyMetrics::default(),
            status: EngineStatus {
                state: EngineLifecycle::Ready,
                ..Default::default()
            },
            last_timings: None,
            output_joiner: StreamingOutputJoiner::new(
                16_000,
                realtime_config.crossfade_samples_16k,
                realtime_config.sola_search_samples_16k,
            ),
            realtime_config,
            stream_config: realtime_config,
            realtime_buffers: RealtimeBufferState::default(),
            chunk_scratch: Vec::with_capacity(realtime_config.chunk_samples_16k),
            converted_scratch: Vec::new(),
            joined_scratch: Vec::new(),
            output_resampler: crate::streaming_resampler::ModelOutputResampler::default(),
            rms_scratch: RmsMixScratch::default(),
            dump_directory: std::env::var_os("VOCAL_TRT_DUMP_STREAM_BLOCKS").map(Into::into),
            adapter: StreamingBackendAdapter::default(),
        })
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        // Complete the fallible device reset before changing host stream state.
        self.pipeline
            .reset_streaming_state()
            .map_err(|error| backend_error("reset TensorRT pipeline", error))?;
        self.window.reset();
        self.output_joiner.reset();
        self.realtime_buffers.reset();
        self.rms_scratch.reset();

        self.last_timings = None;
        self.adapter.reset();
        self.status.ready();
        Ok(())
    }

    pub fn last_timings(&self) -> Option<vocal_tensorrt::RvcTrtTimings> {
        self.last_timings
    }

    pub fn cuda_graph_stats(&self) -> vocal_tensorrt::RvcCudaGraphStats {
        self.pipeline.cuda_graph_stats()
    }

    pub fn window_samples(&self) -> usize {
        self.window.target_samples()
    }

    /// Rebuild the internal TensorRT pipeline while keeping the owning engine
    /// object stable. The caller must ensure the worker is idle; construction
    /// happens entirely in locals so a failed reload leaves the old pipeline
    /// usable.
    fn prepare_pipeline_reload(
        &mut self,
        config: TensorRtReloadConfig,
    ) -> Result<Box<dyn crate::PreparedEngineReload + '_>, EngineError> {
        validate_speaker(config.speaker_id, &self.synth_config)?;
        let env = TensorRtConfig::from_env().map_err(config_error)?;
        let graph_mode =
            vocal_tensorrt::GraphReplayMode::parse(&config.graph_mode).ok_or_else(|| {
                EngineError::InvalidConfig(format!(
                    "invalid TensorRT graph mode: {}",
                    config.graph_mode
                ))
            })?;
        let mut runtime = env.runtime;
        runtime.graph_mode = graph_mode;
        runtime.cuda_graph = config.cuda_graph;
        runtime.native_cuda_graph = config.native_cuda_graph;
        runtime.graph_cache_size = config.graph_cache_size;
        runtime.parallel_acoustic = config.parallel_acoustic;
        runtime.async_audio_d2h = config.async_audio_d2h;
        let backend = TensorRtBackendConfig::with_runtime(
            TensorRtEngineSpec {
                artifacts_path: config.artifacts_path,
                model_package_path: std::path::PathBuf::new(),
                speaker_id: config.speaker_id,
                window_samples: config.window_samples,
            },
            runtime,
            env.diagnostics,
        );
        let artifacts = read_artifacts(&backend.artifacts_path)?;
        let window_samples = backend
            .window_samples
            .unwrap_or_else(|| artifacts.profile.opt_samples.max(1) as usize);
        validate_window(&artifacts, window_samples)?;
        let loaded_retrieval = match &self.retrieval_source {
            RetrievalReloadSource::None => None,
            RetrievalReloadSource::VfrmPath(path) => RetrievalIndex::from_vfrm_path(path)
                .map_err(|error| backend_error("reload FAISS retrieval index", error))?,
            RetrievalReloadSource::InMemory(_) => None,
        };
        let retrieval_ref = match (&self.retrieval_source, &loaded_retrieval) {
            (RetrievalReloadSource::InMemory(index), _) => Some(index),
            (_, Some(index)) => Some(index),
            _ => None,
        };
        let pipeline = load_pipeline(&artifacts, &self.synth_config, &backend, retrieval_ref)?;
        drop(loaded_retrieval);
        let window = StreamingWindow::new(window_samples)?;
        let realtime_config = artifacts.profile.resolved_realtime_config(window_samples);
        let joiner = StreamingOutputJoiner::new(
            16_000,
            realtime_config.crossfade_samples_16k,
            realtime_config.sola_search_samples_16k,
        );
        Ok(crate::reload::prepared_reload(move || {
            self.pipeline = pipeline;
            self.window = window;
            self.realtime_config = realtime_config;
            self.stream_config = realtime_config;
            self.output_joiner = joiner;
            self.realtime_buffers.reset();
            self.rms_scratch.reset();

            self.speaker_id = backend.speaker_id;
            self.last_timings = None;
            self.adapter.reset();
            self.status.ready();
        }))
    }

    fn process_block(
        &mut self,
        format: AudioFormat,
        samples: &[f32],
        sequence: u64,
        config: ConversionConfig,
        output: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        validate_native_conversion(config, self.pipeline.has_retrieval_index())?;
        self.pipeline
            .set_pitch_controls(config.pitch_semitones, config.auto_pitch)
            .map_err(|error| backend_error("set pitch controls", error))?;
        self.pipeline
            .set_retrieval_ratio(config.index_ratio)
            .map_err(|error| backend_error("set FAISS retrieval ratio", error))?;
        self.pipeline
            .set_protect(config.protect)
            .map_err(|error| backend_error("set unvoiced protection", error))?;
        if self
            .adapter
            .format()
            .is_some_and(|previous| previous != format)
        {
            self.reset()?;
        }
        let started = Instant::now();
        let input_frames = if self.pipeline.config.uses_f0 {
            let input_frames = self.adapter.input_into(
                format,
                samples,
                self.realtime_buffers.pending_internal_mut(),
            )?;
            let target_internal = self.stream_config.chunk_samples_16k.max(160);
            let mut chunk_count = 0usize;
            while self
                .realtime_buffers
                .take_internal_chunk_into(target_internal, &mut self.chunk_scratch)
            {
                let block_frames = self
                    .realtime_buffers
                    .next_output_frames(self.chunk_scratch.len(), format.sample_rate);
                let chunk = std::mem::take(&mut self.chunk_scratch);
                let outcome = self.infer_realtime_chunk(
                    format,
                    &chunk,
                    block_frames,
                    sequence.saturating_add(chunk_count as u64),
                    config,
                );
                self.chunk_scratch = chunk;
                outcome?;
                chunk_count = chunk_count.saturating_add(1);
            }
            input_frames
        } else {
            self.chunk_scratch.clear();
            let frames = self
                .adapter
                .input_into(format, samples, &mut self.chunk_scratch)?;
            let window = self.window.push(&self.chunk_scratch)?;
            let result = self
                .pipeline
                .process(window, self.speaker_id)
                .map_err(|error| backend_error("TensorRT inference", error))?;
            self.last_timings = Some(result.timings);
            let resample_result = self.output_resampler.resample_into(
                &result.audio,
                self.model_sample_rate,
                format.sample_rate,
                &mut self.converted_scratch,
            );
            self.pipeline.recycle_audio(result.audio);
            resample_result?;
            tail_into(&self.converted_scratch, frames, &mut self.joined_scratch);
            apply_realtime_dynamics_with_scratch(
                window,
                frames,
                format.sample_rate,
                self.chunk_scratch.len(),
                &mut self.joined_scratch,
                format.sample_rate,
                config.rms_mix_rate,
                config.response_threshold_db,
                &mut self.rms_scratch,
            );
            self.realtime_buffers.append_output(&self.joined_scratch);
            frames
        };
        self.realtime_buffers
            .take_output_interleaved(input_frames, format.channels, output)?;
        let frames = input_frames as u64;
        self.metrics.input_frames = self
            .metrics
            .input_frames
            .saturating_add(input_frames as u64);
        self.metrics.output_frames = self.metrics.output_frames.saturating_add(frames);
        self.metrics.processing_micros = self
            .metrics
            .processing_micros
            .saturating_add(started.elapsed().as_micros() as u64);
        Ok(())
    }

    fn infer_realtime_chunk(
        &mut self,
        format: AudioFormat,
        internal: &[f32],
        block_frames: usize,
        sequence: u64,
        config: ConversionConfig,
    ) -> Result<(), EngineError> {
        let advance_frames = internal.len().div_ceil(160).clamp(1, 1023);
        let window = self.window.push(internal)?;
        let output = self
            .pipeline
            .process_realtime_samples(window, self.speaker_id, advance_frames, internal.len())
            .map_err(|error| backend_error("TensorRT inference", error))?;
        self.last_timings = Some(output.timings);
        // New Synth plans crop after the encoder and already return the
        // publishable tail. Legacy plans return the complete decode and still
        // need the host-side skip_head crop. Length is the ABI-compatible
        // discriminator because both plans report the full RVC frame count in
        // `synth_frames`.
        let full_audio_samples = output.rvc_frames.saturating_mul(
            self.pipeline
                .config
                .upsample_rates
                .iter()
                .try_fold(1usize, |value, rate| value.checked_mul(*rate as usize))
                .ok_or_else(|| {
                    EngineError::BackendUnavailable(
                        "TensorRT Synth upsample product overflow".into(),
                    )
                })?,
        );
        let model_audio: Cow<'_, [f32]> = if output.audio.len() >= full_audio_samples {
            crop_realtime_audio(
                &output.audio,
                output.rvc_frames,
                self.realtime_config,
                full_audio_samples / output.rvc_frames.max(1),
            )
        } else {
            Cow::Borrowed(&output.audio)
        };
        // Missing startup history is already represented by left-padded
        // silence. Publishing the valid tail preserves the first utterance.
        let resample_result = self.output_resampler.resample_into(
            &model_audio,
            self.model_sample_rate,
            format.sample_rate,
            &mut self.converted_scratch,
        );
        let model_audio_len = model_audio.len();
        drop(model_audio);
        self.pipeline.recycle_audio(output.audio);
        resample_result?;
        apply_realtime_dynamics_with_scratch(
            window,
            model_audio_len,
            self.model_sample_rate,
            internal.len(),
            &mut self.converted_scratch,
            format.sample_rate,
            config.rms_mix_rate,
            config.response_threshold_db,
            &mut self.rms_scratch,
        );
        if let Some(directory) = &self.dump_directory {
            let path = directory.join(format!("block-{sequence:04}.f32"));
            let bytes = self
                .converted_scratch
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>();
            let _ = std::fs::write(path, bytes);
        }
        if self.output_joiner.sample_rate() != format.sample_rate {
            self.output_joiner = StreamingOutputJoiner::new(
                format.sample_rate,
                self.stream_config.crossfade_samples_16k,
                self.stream_config.sola_search_samples_16k,
            );
        }
        self.output_joiner.process_into(
            &self.converted_scratch,
            block_frames,
            &mut self.joined_scratch,
        );
        self.realtime_buffers.append_output(&self.joined_scratch);
        Ok(())
    }
}

impl InferenceEngine for TensorRtEngine {
    fn flush_idle_caches(&mut self) {
        self.pipeline.persist_runtime_caches();
    }
    fn preferred_batch_frames(&self, format: AudioFormat) -> usize {
        crate::pipeline::resampled_len(
            self.stream_config.chunk_samples_16k,
            16_000,
            format.sample_rate,
        )
    }

    fn reset_stream(&mut self) -> Result<(), EngineError> {
        self.reset()
    }

    fn recalibrate_pitch(&mut self) -> Result<(), EngineError> {
        let pending_samples = self
            .realtime_buffers
            .pending_internal_len()
            .saturating_add(self.adapter.history_samples_16k());
        self.pipeline
            .reset_pitch_matching_with_pending_samples(pending_samples)
            .map_err(|error| backend_error("recalibrate TensorRT pitch matching", error))
    }

    fn validate_config(&self, config: ConversionConfig) -> Result<(), EngineError> {
        validate_native_conversion(config, self.pipeline.has_retrieval_index())
    }

    fn supports_retrieval_ratio(&self) -> bool {
        self.pipeline.has_retrieval_index()
    }

    fn prepare_reload_config(
        &mut self,
        config: EngineReloadConfig,
    ) -> Result<Box<dyn crate::PreparedEngineReload + '_>, EngineError> {
        if config.backend != crate::BackendKind::TensorRtRtx {
            return Err(EngineError::InvalidConfig(
                "TensorRT engine cannot switch backend in place".into(),
            ));
        }
        let spec = config.tensorrt.ok_or_else(|| {
            EngineError::InvalidConfig("TensorRT reload requires execution settings".into())
        })?;
        self.prepare_pipeline_reload(spec)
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
            .map_err(|error| EngineError::InvalidState(error.into()))?;
        if let Err(error) = crate::validate_audio_samples(format, samples) {
            self.status.failure(error.to_string());
            logging::failed(&error);
            return Err(error);
        }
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

pub fn create_tensorrt_engine(
    model: ModelDescriptor,
    spec: TensorRtEngineSpec,
) -> Result<Box<dyn InferenceEngine>, EngineError> {
    Ok(Box::new(TensorRtEngine::from_spec(model, spec)?))
}

fn read_artifacts(path: &Path) -> Result<RvcTrtPipelineArtifacts, EngineError> {
    let bytes = fs::read(path).map_err(|error| {
        EngineError::BackendUnavailable(format!(
            "read TensorRT artifacts {}: {error}",
            path.display()
        ))
    })?;
    serde_json::from_slice(&bytes).map_err(|error| {
        EngineError::BackendUnavailable(format!(
            "parse TensorRT artifact manifest {}: {error}",
            path.display()
        ))
    })
}

#[cfg(test)]
fn realtime_config_for_window(window_samples: usize) -> RvcRealtimeConfig {
    vocal_tensorrt::RvcTrtProfile::reference().resolved_realtime_config(window_samples)
}

fn crop_realtime_audio<'a>(
    audio: &'a [f32],
    rvc_frames: usize,
    realtime: RvcRealtimeConfig,
    upsample: usize,
) -> Cow<'a, [f32]> {
    let skip_head = realtime.extra_samples_16k / 160;
    let return_frames = rvc_frames.saturating_sub(skip_head).max(1);
    let start = rvc_frames
        .saturating_sub(return_frames)
        .saturating_mul(upsample);
    let expected = return_frames.saturating_mul(upsample);
    if start + expected <= audio.len() {
        return Cow::Borrowed(&audio[start..start + expected]);
    }
    let mut output = vec![0.0; expected];
    if start < audio.len() {
        let copied = (audio.len() - start).min(expected);
        output[..copied].copy_from_slice(&audio[start..start + copied]);
    }
    Cow::Owned(output)
}

fn load_pipeline(
    artifacts: &RvcTrtPipelineArtifacts,
    synth_config: &RvcSynthConfig,
    backend: &TensorRtBackendConfig,
    retrieval: Option<&RetrievalIndex>,
) -> Result<RvcTrtPipeline, EngineError> {
    RvcTrtPipeline::load_with_runtime_config_and_retrieval(
        artifacts,
        synth_config.clone(),
        backend.runtime.clone(),
        backend.diagnostics.clone(),
        retrieval,
    )
    .map_err(|error| backend_error("load TensorRT pipeline", error))
}

fn validate_window(
    artifacts: &RvcTrtPipelineArtifacts,
    window_samples: usize,
) -> Result<(), EngineError> {
    let profile = &artifacts.profile;
    if window_samples < profile.min_samples.max(0) as usize
        || window_samples > profile.max_samples.max(0) as usize
        || !window_samples.is_multiple_of(160)
    {
        return Err(EngineError::InvalidConfig(format!(
            "TensorRT window {} is outside profile [{}..={}] or is not 160-sample aligned",
            window_samples, profile.min_samples, profile.max_samples
        )));
    }
    Ok(())
}

fn validate_native_conversion(
    config: ConversionConfig,
    has_retrieval_index: bool,
) -> Result<(), EngineError> {
    crate::validate_conversion(config)?;
    if config.index_ratio != 0.0 && !has_retrieval_index {
        return Err(EngineError::InvalidConfig(
            "TensorRT backend has no loaded feature index; index_ratio must be 0".into(),
        ));
    }
    Ok(())
}

fn validate_speaker(speaker: i32, synth: &RvcSynthConfig) -> Result<(), EngineError> {
    if speaker < 0 || speaker as i64 >= synth.speakers as i64 {
        return Err(EngineError::InvalidConfig(format!(
            "TensorRT speaker ID {speaker} is outside 0..{}",
            synth.speakers
        )));
    }
    Ok(())
}

fn config_error(error: impl std::fmt::Display) -> EngineError {
    EngineError::BackendUnavailable(format!("read TensorRT runtime configuration: {error}"))
}

fn backend_error(stage: &str, error: impl std::fmt::Display) -> EngineError {
    EngineError::BackendUnavailable(format!("{stage}: {error}"))
}

#[cfg(test)]
mod tests {
    use super::{crop_realtime_audio, realtime_config_for_window, validate_native_conversion};

    #[test]
    fn conversion_validation_accepts_protection_range_without_an_index() {
        for protect in [0.0, 0.33, 0.5, 1.0] {
            let config = vocal_types::ConversionConfig {
                protect,
                ..Default::default()
            };
            validate_native_conversion(config, false).unwrap();
            validate_native_conversion(config, true).unwrap();
        }
        for protect in [f32::NAN, -0.1, 1.1] {
            assert!(
                validate_native_conversion(
                    vocal_types::ConversionConfig {
                        protect,
                        ..Default::default()
                    },
                    true
                )
                .is_err()
            );
        }
        assert!(
            validate_native_conversion(
                vocal_types::ConversionConfig {
                    index_ratio: 0.5,
                    ..Default::default()
                },
                false
            )
            .is_err()
        );
        assert!(
            validate_native_conversion(
                vocal_types::ConversionConfig {
                    pitch_semitones: f32::NAN,
                    ..Default::default()
                },
                true
            )
            .is_err()
        );
    }

    #[test]
    fn host_crop_keeps_the_reference_tail_length() {
        let audio: Vec<_> = (0..70 * 400).map(|sample| sample as f32).collect();
        let cropped = crop_realtime_audio(&audio, 70, realtime_config_for_window(11_200), 400);
        assert_eq!(cropped.len(), 62 * 400);
        assert_eq!(cropped[0], 8.0 * 400.0);

        let audio: Vec<_> = (0..281 * 400).map(|sample| sample as f32).collect();
        let cropped = crop_realtime_audio(&audio, 281, realtime_config_for_window(44_960), 400);
        assert_eq!(cropped.len(), 31 * 400);
        assert_eq!(cropped[0], 250.0 * 400.0);
    }
}
