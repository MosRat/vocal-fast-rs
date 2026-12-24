pub(crate) mod retrieval;
use crate::{
    DirectMlConfig, DirectMlDevice, DirectMlError, DirectMlGraph, GraphOutput, Precision,
    graph::{DType, GraphBuilder, Op, Tensor},
    models,
};
use retrieval::{PreparedRetrieval, Retrieval};
use std::time::Instant;
use vocal_model::{ModelPackage, RetrievalIndex};

pub use crate::sources::DirectMlSources;

/// Values that change without recompiling the fixed graph.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DirectMlControls {
    pub speaker_id: usize,
    pub pitch_semitones: f32,
    pub auto_pitch: vocal_types::AutoPitchConfig,
    pub index_ratio: f32,
    pub protect: f32,
    pub valid_frames: usize,
}
impl DirectMlControls {
    pub fn new(valid_frames: usize) -> Self {
        Self {
            speaker_id: 0,
            pitch_semitones: 0.,
            // Low-level diagnostics retain explicit controls. Engine defaults
            // are supplied by the shared ConversionConfig, which enables it.
            auto_pitch: vocal_types::AutoPitchConfig::disabled(),
            index_ratio: 0.,
            protect: 0.33,
            valid_frames,
        }
    }
}
pub struct DirectMlPipeline {
    graph: DirectMlGraph,
    config: DirectMlConfig,
    pub sample_rate: u32,
    pub frames: usize,
    pub hubert_frames: usize,
    pub speakers: usize,
    pub latent_channels: usize,
    pub feature_width: usize,
    pub upsample: usize,
    pub build_ms: f64,
    retrieval: Option<Retrieval>,
    seed: u64,
    compact_random: Vec<f32>,
    audio_workspace: Vec<f32>,
    random_workspace: Vec<f32>,
    noise_workspace: Vec<f32>,
    calibration_mask_workspace: Vec<f32>,
    calibration_fresh_samples: usize,
    calibration_skip_samples: usize,
    advance_noted: bool,
    last_auto_pitch: Option<vocal_types::AutoPitchConfig>,
    pending_pitch_reset: bool,
    input_order: Vec<usize>,
}
pub struct DirectMlPipelineOutput {
    pub audio: Vec<f32>,
    pub gpu_ms: f64,
    pub total_ms: f64,
    pub debug: GraphOutput,
}
/// Graph constants are self-contained. Source packages and parsed indices may
/// be released before the driver compiles and initializes its GPU resources.
struct PreparedPipeline {
    builder: GraphBuilder,
    config: DirectMlConfig,
    sample_rate: u32,
    frames: usize,
    hubert_frames: usize,
    speakers: usize,
    latent_channels: usize,
    feature_width: usize,
    upsample: usize,
    retrieval: Option<PreparedRetrieval>,
    started: Instant,
}
impl PreparedPipeline {
    fn compile(self) -> Result<DirectMlPipeline, DirectMlError> {
        tracing::info!(
            nodes = self.builder.nodes.borrow().len(),
            window = self.config.window_samples,
            execution = ?self.config.execution,
            precision = ?self.config.precision,
            "compiling native DirectML RVC graph"
        );
        let device = DirectMlDevice::from_config(&self.config)?;
        let retrieval = self
            .retrieval
            .map(|stage| stage.compile(&device))
            .transpose()?;
        let graph = device.compile(&self.builder)?;
        let names = [
            "waveform",
            "threshold",
            "pitch_shift",
            "auto_pitch_enabled",
            "auto_pitch_target",
            "pitch_match_reset",
            "pitch_calibration_mask",
            "original",
            "retrieved",
            "protect",
            "p_len",
            "sid",
            "rnd",
            "nsf_noise",
        ];
        let input_order = graph
            .input_names()
            .map(|name| {
                names
                    .iter()
                    .position(|n| *n == name)
                    .ok_or_else(|| DirectMlError::Graph(format!("unknown pipeline input {name}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(DirectMlPipeline {
            graph,
            config: self.config,
            sample_rate: self.sample_rate,
            frames: self.frames,
            hubert_frames: self.hubert_frames,
            speakers: self.speakers,
            latent_channels: self.latent_channels,
            feature_width: self.feature_width,
            upsample: self.upsample,
            build_ms: self.started.elapsed().as_secs_f64() * 1000.,
            retrieval,
            compact_random: Vec::new(),
            audio_workspace: Vec::new(),
            seed: 0x1234_5678_9abc_def0,
            random_workspace: vec![0.; self.latent_channels * self.frames],
            noise_workspace: vec![0.; self.frames * self.upsample],
            calibration_mask_workspace: vec![1.0; self.frames],
            calibration_fresh_samples: usize::MAX,
            calibration_skip_samples: 0,
            advance_noted: false,
            last_auto_pitch: None,
            pending_pitch_reset: false,
            input_order,
        })
    }
}
pub(crate) fn frontend(
    g: &GraphBuilder,
    h: &Tensor,
    pitchf: &Tensor,
    frames: usize,
    shift: &Tensor,
) -> (Tensor, Tensor, Tensor) {
    let indices = (0..frames)
        .map(|i| (i / 2).min(h.shape[1] - 1) as i32)
        .collect::<Vec<_>>();
    let feats = g.gather(h, &g.integers(&indices, &[frames]), 1);
    let pitchf = g.mul(&g.slice(pitchf, 1, 0, frames, 1), shift);
    let min = 1127. * (50f32 / 700.).ln_1p();
    let max = 1127. * (1100f32 / 700.).ln_1p();
    let mel = g.scale(
        &g.unary(
            Op::Log,
            &g.add(&g.scale(&pitchf, 1. / 700.), &g.scalar(1., Precision::Fp32)),
        ),
        1127.,
    );
    let coarse = g.add(
        &g.scale(
            &g.sub(&mel, &g.scalar(min, Precision::Fp32)),
            254. / (max - min),
        ),
        &g.scalar(1., Precision::Fp32),
    );
    let coarse = g.binary(
        Op::Min,
        &g.binary(Op::Max, &coarse, &g.scalar(1., Precision::Fp32)),
        &g.scalar(255., Precision::Fp32),
    );
    (
        feats,
        g.cast(&g.unary(Op::Round, &coarse), DType::I32),
        pitchf,
    )
}
impl DirectMlPipeline {
    pub fn from_sources(sources: &DirectMlSources) -> Result<Self, DirectMlError> {
        let source = vocal_model::SynthSource::open(&sources.synth)?;
        let (_, _, sc) = vocal_model::read_rvc_synth_header(&sources.synth)?;
        let prepared = Self::prepare(
            sc,
            || source.weights(),
            || vocal_model::load_cache_shared(&sources.hubert),
            || vocal_model::load_cache_shared(&sources.rmvpe),
            || -> Result<_, DirectMlError> {
                if !sources.enable_retrieval {
                    return Ok(None);
                }
                source.index()?.map(Some).ok_or_else(|| {
                    DirectMlError::Config("retrieval enabled without an index in VFRM".into())
                })
            },
            sources.config.clone(),
        )?;
        // Loading canonical sources and converting graph constants can free
        // hundreds of MiB on an otherwise idle control thread. Return those
        // pages before the driver allocates its compiled operator resources.
        // This construction boundary is never part of inference replay.
        #[cfg(directml_native)]
        unsafe {
            libmimalloc_sys::mi_collect(true);
        }
        prepared.compile()
    }
    pub fn build(
        synth: &ModelPackage,
        hubert: &ModelPackage,
        rmvpe: &ModelPackage,
        index: Option<&RetrievalIndex>,
        config: DirectMlConfig,
    ) -> Result<Self, DirectMlError> {
        Self::prepare(
            synth.validate_rvc_synth()?,
            || Ok(synth),
            || Ok(hubert),
            || Ok(rmvpe),
            || Ok(index),
            config,
        )?
        .compile()
    }
    // Lower each package into graph-owned constants before opening the next.
    // Borrowed build() inputs use the same lowering without copying weights.
    fn prepare<
        P: std::ops::Deref<Target = ModelPackage>,
        I: std::borrow::Borrow<RetrievalIndex>,
    >(
        sc: vocal_model::RvcSynthConfig,
        load_synth: impl FnOnce() -> Result<P, vocal_model::ModelError>,
        load_hubert: impl FnOnce() -> Result<P, vocal_model::ModelError>,
        load_rmvpe: impl FnOnce() -> Result<P, vocal_model::ModelError>,
        load_index: impl FnOnce() -> Result<Option<I>, DirectMlError>,
        config: DirectMlConfig,
    ) -> Result<PreparedPipeline, DirectMlError> {
        config.validate()?;
        let started = Instant::now();
        let version = vocal_model::RvcVersion::from_feature_width(sc.feature_width)?;
        let stage_mask = (1u32 << sc.upsample_rates.len()) - 1;
        if (config.precision.synth_fp32_stage_mask | config.precision.synth_noise_fp16_stage_mask)
            & !stage_mask
            != 0
        {
            return Err(DirectMlError::Config(
                "Synth precision mask exceeds model stages".into(),
            ));
        }
        let hubert_frames = (config.window_samples - 400) / 320 + 1;
        let frames = if config.append_hubert_frame {
            config.window_samples / 160
        } else {
            (config.window_samples / 160).min(hubert_frames * 2)
        };
        let upsample = sc.upsample_rates.iter().product::<u64>() as usize;
        let g = GraphBuilder::default();
        let wave = g.input("waveform", &[1, config.window_samples], DType::F32);
        let hubert = load_hubert()?;
        hubert.validate_hubert_for_rvc(version)?;
        let h = models::hubert_for_rvc(&g, &hubert, &wave, &config.precision, version)?;
        drop(hubert);
        let hubert_frames = h.shape[1];
        // Only indexed voices need a dispatch boundary. Keep one copy of
        // each model and switch search on/off without recompilation.
        let (g, wave, original, h, retrieval) = if let Some(index) = load_index()? {
            g.mark("features", &h);
            let retrieval =
                PreparedRetrieval::new(g, &h.shape, index.borrow(), config.retrieval_search)?;
            let g = GraphBuilder::default();
            let wave = g.input("waveform", &[1, config.window_samples], DType::F32);
            let original = g.input("original", &h.shape, DType::F32);
            let retrieved = g.input("retrieved", &h.shape, DType::F32);
            (g, wave, original, retrieved, Some(retrieval))
        } else {
            if config.debug_outputs {
                g.mark("hubert_raw", &h);
                g.mark("hubert_features", &h);
            }
            (g, wave, h.clone(), h, None)
        };
        let threshold = g.input("threshold", &[1], DType::F32);
        let shift = g.input("pitch_shift", &[1], DType::F32);
        let protect = g.input("protect", &[1], DType::F32);
        let length = g.input("p_len", &[1], DType::I32);
        let sid = g.input("sid", &[1], DType::I32);
        let crop = if config.debug_outputs {
            0
        } else {
            config.skip_head_frames
        };
        if crop >= frames {
            return Err(DirectMlError::Config(
                "Synth crop exceeds available frames".into(),
            ));
        }
        let rnd = g.input(
            "rnd",
            &[
                1,
                sc.latent_channels as usize,
                frames - crop.saturating_sub(24),
            ],
            DType::F32,
        );
        let noise = g.input("nsf_noise", &[1, 1, (frames - crop) * upsample], DType::F32);
        if config.debug_outputs {
            g.mark("synth_random", &rnd);
            g.mark("synth_noise", &noise);
        }
        let rmvpe = load_rmvpe()?;
        let pitchf = crate::f0::build(&g, &rmvpe, &wave, &threshold, &config)?;
        drop(rmvpe);
        let pitchf_aligned = if pitchf.shape[1] == frames {
            pitchf.clone()
        } else {
            g.slice(&pitchf, 1, 0, frames, 1)
        };
        let shift = crate::pitch_matching::build(&g, &pitchf_aligned, &shift, config.debug_outputs);
        let (mut feats, pitch, pitchf) = frontend(&g, &h, &pitchf, frames, &shift);
        if retrieval.is_some() && sc.uses_f0 {
            let (raw, _, _) = frontend(
                &g,
                &original,
                &pitchf,
                frames,
                &g.scalar(1., Precision::Fp32),
            );
            let voiced = g.binary(Op::Greater, &pitchf, &g.scalar(0., Precision::Fp32));
            let enabled = g.binary(Op::Less, &protect, &g.scalar(0.5, Precision::Fp32));
            let amount = g.select(
                &enabled,
                &g.select(&voiced, &g.scalar(1., Precision::Fp32), &protect),
                &g.scalar(1., Precision::Fp32),
            );
            let amount = g.reshape(&amount, &[1, frames, 1]);
            feats = g.add(
                &g.mul(&feats, &amount),
                &g.mul(&raw, &g.sub(&g.scalar(1., Precision::Fp32), &amount)),
            );
        }
        if config.debug_outputs {
            g.mark("feats", &feats);
            g.mark("pitchf", &pitchf);
            g.mark("pitch", &pitch);
        }
        let synth = load_synth()?;
        if synth.validate_rvc_synth()? != sc {
            return Err(DirectMlError::Config(
                "voice configuration changed while loading".into(),
            ));
        }
        let audio = models::synth(
            &g,
            &synth,
            &feats,
            &pitch,
            &pitchf,
            &length,
            &sid,
            &rnd,
            &noise,
            config.skip_head_frames,
            &config.precision,
            config.debug_outputs,
        )?;
        g.mark("audio", &audio);
        Ok(PreparedPipeline {
            builder: g,
            config,
            sample_rate: sc.sample_rate,
            frames,
            hubert_frames,
            speakers: sc.speakers as usize,
            latent_channels: sc.latent_channels as usize,
            feature_width: sc.feature_width as usize,
            upsample,
            started,
            retrieval,
        })
    }
    /// Return an owned output buffer for reuse by the next inference.
    pub fn recycle_audio(&mut self, audio: Vec<f32>) {
        self.audio_workspace = audio;
    }

    pub fn has_retrieval_index(&self) -> bool {
        self.retrieval.is_some()
    }
    /// Shape/precision changes require a newly compiled graph. Expose its
    /// actual policy read-only so callers cannot silently change replay rules.
    pub fn config(&self) -> &DirectMlConfig {
        &self.config
    }
    pub fn memory(&self) -> crate::GraphMemory {
        let mut memory = self.graph.memory();
        if let Some(stages) = &self.retrieval {
            memory += stages.encoder.memory();
            memory += stages.search.memory();
        }
        memory
    }
    pub fn reset(&mut self) -> Result<(), DirectMlError> {
        self.graph.reset_states()?;
        self.seed = 0x1234_5678_9abc_def0;
        self.pending_pitch_reset = false;
        self.calibration_fresh_samples = usize::MAX;
        self.advance_noted = false;
        self.calibration_skip_samples = 0;
        Ok(())
    }

    /// Schedule a pitch-matching unlock on the next inference step without
    /// wiping rolling F0 history or forcing a full DirectML state reset.
    pub fn reset_pitch_matching(&mut self) {
        self.reset_pitch_matching_with_pending_samples(0);
    }

    /// Schedule a pitch-matching unlock and skip `pending_samples_16k` already
    /// buffered by the caller prior to the recalibration request.
    pub fn reset_pitch_matching_with_pending_samples(&mut self, pending_samples_16k: usize) {
        self.pending_pitch_reset = true;
        self.calibration_fresh_samples = 0;
        self.advance_noted = false;
        self.calibration_skip_samples = pending_samples_16k;
    }

    /// Record the exact number of 16 kHz samples entering the rolling waveform
    /// window for the upcoming streaming inference so recalibration admits only
    /// frames composed 100% of post-request samples.
    pub fn note_streaming_advance_samples(&mut self, advance_samples_16k: usize) {
        self.advance_noted = true;
        let skipped = advance_samples_16k.min(self.calibration_skip_samples);
        self.calibration_skip_samples -= skipped;
        let fresh_advance = advance_samples_16k - skipped;
        if self.calibration_fresh_samples < usize::MAX {
            self.calibration_fresh_samples =
                self.calibration_fresh_samples.saturating_add(fresh_advance);
            if self.calibration_fresh_samples >= self.config.window_samples {
                self.calibration_fresh_samples = usize::MAX;
            }
        }
    }
    pub fn process(
        &mut self,
        waveform: &[f32],
        controls: &DirectMlControls,
    ) -> Result<DirectMlPipelineOutput, DirectMlError> {
        let started = Instant::now();
        let mut random = std::mem::take(&mut self.random_workspace);
        let mut noise = std::mem::take(&mut self.noise_workspace);
        let skip = if self.config.debug_outputs {
            0
        } else {
            self.config.skip_head_frames
        };
        use vocal_types::excitation::Generator;
        Generator::Xorshift.fill(
            &mut random,
            &mut self.seed,
            self.frames,
            skip.saturating_sub(24),
        );
        Generator::Xorshift.fill(
            &mut noise,
            &mut self.seed,
            self.frames * self.upsample,
            skip * self.upsample,
        );
        let result = self.process_inner(waveform, controls, &random, &noise, false);
        self.random_workspace = random;
        self.noise_workspace = noise;
        let mut result = result?;
        result.total_ms = started.elapsed().as_secs_f64() * 1000.;
        Ok(result)
    }
    pub fn process_exact(
        &mut self,
        waveform: &[f32],
        controls: &DirectMlControls,
        random: &[f32],
        noise: &[f32],
    ) -> Result<DirectMlPipelineOutput, DirectMlError> {
        self.process_inner(waveform, controls, random, noise, true)
    }
    fn process_inner(
        &mut self,
        waveform: &[f32],
        controls: &DirectMlControls,
        random: &[f32],
        noise: &[f32],
        validate_prng: bool,
    ) -> Result<DirectMlPipelineOutput, DirectMlError> {
        let started = Instant::now();
        let DirectMlControls {
            speaker_id: speaker,
            pitch_semitones: semitones,
            auto_pitch,
            index_ratio,
            protect,
            valid_frames,
        } = *controls;
        auto_pitch
            .validate()
            .map_err(|e| DirectMlError::Config(e.to_string()))?;
        if waveform.len() != self.config.window_samples
            || waveform.iter().any(|v| !v.is_finite())
            || speaker >= self.speakers
            || valid_frames == 0
            || valid_frames > self.frames
            || !semitones.is_finite()
            || !(-96. ..=96.).contains(&semitones)
            || !index_ratio.is_finite()
            || !(0. ..=1.).contains(&index_ratio)
            || (index_ratio > 0. && self.retrieval.is_none())
            || !protect.is_finite()
            || !(0. ..=1.).contains(&protect)
            || random.len() != self.frames * self.latent_channels
            || noise.len() != self.frames * self.upsample
            || (validate_prng && random.iter().chain(noise).any(|v| !v.is_finite()))
        {
            return Err(DirectMlError::Config(
                "invalid waveform, speaker, pitch, retrieval or random binding".into(),
            ));
        }
        if !self.advance_noted {
            self.note_streaming_advance_samples(waveform.len());
        }
        self.advance_noted = false;
        let threshold = 0.03f32.to_le_bytes();
        let reset_pitch =
            self.pending_pitch_reset || self.last_auto_pitch.is_some_and(|old| old != auto_pitch);
        let pitch_match_reset = f32::from(u8::from(reset_pitch)).to_le_bytes();
        vocal_types::compute_pitch_calibration_mask_into(
            waveform,
            self.frames,
            &mut self.calibration_mask_workspace,
        );
        let stale_samples = waveform
            .len()
            .saturating_sub(self.calibration_fresh_samples);
        let min_frame = stale_samples
            .div_ceil(vocal_types::PITCH_CALIBRATION_FRAME_SAMPLES)
            .min(self.frames);
        self.calibration_mask_workspace[..min_frame].fill(0.0);
        let auto_enabled = f32::from(u8::from(auto_pitch.enabled)).to_le_bytes();
        let auto_target = auto_pitch.target_hz.to_le_bytes();
        let shift = 2f32.powf(semitones / 12.).to_le_bytes();
        let len = (valid_frames as i32).to_le_bytes();
        let sid = (speaker as i32).to_le_bytes();
        let protect = protect.to_le_bytes();
        let mut timings = crate::GpuTimings::default();
        let mut stage_ms = 0.;
        let (original, retrieved): (&[f32], &[f32]) = if let Some(stages) = &mut self.retrieval {
            stages.run(waveform, index_ratio, &mut timings, &mut stage_ms)?
        } else {
            (&[], &[])
        };
        let crop = if self.config.debug_outputs {
            0
        } else {
            self.config.skip_head_frames
        };
        let compact = vocal_types::excitation::packed_tail(
            random,
            self.frames,
            crop.saturating_sub(24),
            &mut self.compact_random,
        );
        let candidates = [
            ("waveform", bytes(waveform)),
            ("threshold", &threshold),
            ("pitch_shift", &shift),
            ("auto_pitch_enabled", &auto_enabled),
            ("auto_pitch_target", &auto_target),
            ("pitch_match_reset", &pitch_match_reset),
            (
                "pitch_calibration_mask",
                bytes(&self.calibration_mask_workspace),
            ),
            ("original", bytes(original)),
            ("retrieved", bytes(retrieved)),
            ("protect", &protect),
            ("p_len", &len),
            ("sid", &sid),
            ("rnd", bytes(compact)),
            ("nsf_noise", bytes(&noise[crop * self.upsample..])),
        ];
        let mut ordered = [("", &[][..]); 14];
        for (slot, index) in ordered.iter_mut().zip(&self.input_order) {
            *slot = candidates[*index];
        }
        let inputs = &ordered[..self.input_order.len()];
        let (audio, mut result) = if self.config.debug_outputs {
            let result = self.graph.run(inputs)?;
            (result.f32("audio")?, result)
        } else {
            self.graph.run_f32_reusing(
                "audio",
                inputs,
                std::mem::take(&mut self.audio_workspace),
            )?
        };
        self.last_auto_pitch = Some(auto_pitch);
        self.pending_pitch_reset = false;
        result.gpu_timings += timings;
        result.gpu_ms += timings.dispatch_ms;
        result.total_ms += stage_ms;
        if self.config.debug_outputs && !original.is_empty() {
            result.push_f32("hubert_raw", original);
            result.push_f32("hubert_features", retrieved);
        }
        if audio.iter().any(|v| !v.is_finite()) {
            return Err(DirectMlError::Runtime(
                "non-finite DirectML audio output".into(),
            ));
        }
        Ok(DirectMlPipelineOutput {
            audio,
            gpu_ms: result.gpu_ms,
            total_ms: started.elapsed().as_secs_f64() * 1000.,
            debug: result,
        })
    }
}

pub(crate) fn fill_normal(values: &mut [f32], seed: &mut u64) {
    vocal_types::excitation::Generator::Xorshift.fill(values, seed, values.len().max(1), 0);
}

fn bytes(slice: &[f32]) -> &[u8] {
    // Each f32 is initialized and the byte view never outlives the input.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), std::mem::size_of_val(slice)) }
}
