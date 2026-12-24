use crate::{
    CpuConfig, CpuError, CpuGraph, CpuNodeTiming, CpuQuantization, CpuQuantizationPreset,
    CpuQuantizedOperator, pitch::CpuPitchStage, runtime::bytes,
};
use std::{path::PathBuf, time::Instant};
use vocal_graph::{
    PrecisionConfig,
    graph::{DType, GraphBuilder},
    models,
};
use vocal_types::{ConversionConfig, PitchMatcher};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CpuSources {
    pub synth: PathBuf,
    pub hubert: PathBuf,
    pub rmvpe: PathBuf,
}
pub struct CpuPipeline {
    pub config: CpuConfig,
    pub sample_rate: u32,
    pub frames: usize,
    pub hubert_frames: usize,
    pub latent_channels: usize,
    pub feature_width: usize,
    pub uses_f0: bool,
    pub upsample: usize,
    speakers: usize,
    hubert: CpuGraph,
    rmvpe: CpuPitchStage,
    synth: CpuGraph,
    index: Option<vocal_model::RetrievalIndex>,
    search: Option<crate::retrieval::Search>,
    random: Vec<f32>,
    noise: Vec<f32>,
    seed: u64,
    compact_random: Vec<f32>,
    audio_workspace: Vec<f32>,
    matcher: PitchMatcher,
    calibration_mask: Vec<f32>,
    calibration_fresh_samples: usize,
    calibration_skip_samples: usize,
    advance_noted: bool,
    buffers: PipelineBuffers,
}
#[derive(Default)]
struct PipelineBuffers {
    raw: Vec<f32>,
    features: Vec<f32>,
    f0: Vec<f32>,
    pitchf: Vec<f32>,
    feats: Vec<f32>,
    pitch_bytes: Vec<u8>,
}
pub struct CpuPipelineOutput {
    pub audio: Vec<f32>,
    pub feature_ms: f64,
    pub pitch_ms: f64,
    pub retrieval_ms: f64,
    pub synth_ms: f64,
    pub total_ms: f64,
    pub debug: std::collections::BTreeMap<String, Vec<u8>>,
    pub timings: Vec<CpuNodeTiming>,
}
impl CpuPipeline {
    pub fn memory_usage(&self) -> std::collections::BTreeMap<&'static str, crate::CpuMemory> {
        let mut usage = std::collections::BTreeMap::from([
            ("hubert", self.hubert.memory_usage()),
            ("rmvpe", self.rmvpe.graph.memory_usage()),
            ("synth", self.synth.memory_usage()),
        ]);
        if let (Some(index), Some(search)) = (&self.index, &self.search) {
            usage.insert("retrieval", search.memory_usage(index));
        }
        usage
    }
    /// Return an owned output buffer for reuse by the next inference.
    pub fn recycle_audio(&mut self, audio: Vec<f32>) {
        self.audio_workspace = audio;
    }

    pub fn has_retrieval_index(&self) -> bool {
        self.index.is_some()
    }
    pub fn from_sources(sources: &CpuSources, config: CpuConfig) -> Result<Self, CpuError> {
        Self::from_sources_impl(sources, config, None, false)
    }
    pub fn from_sources_calibration(
        sources: &CpuSources,
        config: CpuConfig,
        recipe: &CpuQuantization,
    ) -> Result<Self, CpuError> {
        Self::from_sources_impl(sources, config, Some(recipe), true)
    }
    pub fn from_sources_quantized(
        sources: &CpuSources,
        config: CpuConfig,
        recipe: &CpuQuantization,
    ) -> Result<Self, CpuError> {
        Self::from_sources_impl(sources, config, Some(recipe), false)
    }
    /// Compile an opt-in precision preset with caller-supplied calibration.
    /// Reject partial graph coverage; do not calibrate from inference inputs.
    pub fn from_sources_preset(
        sources: &CpuSources,
        config: CpuConfig,
        preset: CpuQuantizationPreset,
        calibration: std::collections::BTreeMap<String, Vec<f32>>,
    ) -> Result<Self, CpuError> {
        let version = vocal_model::inspect_model_artifact(&sources.synth)?
            .manifest
            .rvc_version()?;
        let recipe = preset.calibrated_recipe_for_rvc(calibration, version)?;
        let pipeline = Self::from_sources_quantized(sources, config, &recipe)?;
        preset.validate_coverage_for_rvc(&pipeline.quantized_operators(), version)?;
        Ok(pipeline)
    }
    pub fn calibration(&self) -> Result<std::collections::BTreeMap<String, Vec<f32>>, CpuError> {
        let mut result = self.hubert.calibration()?;
        result.extend(self.rmvpe.graph.calibration()?);
        result.extend(self.synth.calibration()?);
        Ok(result)
    }
    pub fn quantized_operators(&self) -> Vec<CpuQuantizedOperator> {
        [
            self.hubert.quantized_operators(),
            self.rmvpe.graph.quantized_operators(),
            self.synth.quantized_operators(),
        ]
        .concat()
    }
    fn from_sources_impl(
        sources: &CpuSources,
        config: CpuConfig,
        recipe: Option<&CpuQuantization>,
        calibration_only: bool,
    ) -> Result<Self, CpuError> {
        config.validate()?;
        // One pool per pipeline. Stages within it run sequentially and share
        // workers, while unrelated sessions never contend for a single job slot.
        let compile =
            |g, owner| CpuGraph::compile_impl(g, &config, recipe, calibration_only, owner);
        let precision = PrecisionConfig::fp32();
        // The Synth metadata selects the acoustic layer before compilation.
        // Drop this temporary reference so stage packing keeps bounded lifetimes.
        let source = vocal_model::SynthSource::open(&sources.synth)?;
        let version = vocal_model::inspect_model_artifact(&sources.synth)?
            .manifest
            .rvc_version()?;
        let feature_width = version.feature_width();
        // Finish packing and release each source package before loading the
        // next stage. Raw packages, graph constants and packed weights are
        // otherwise simultaneously resident during the entire compilation.
        let (hubert, hubert_frames) = {
            let package = vocal_model::load_cache_shared(&sources.hubert)?;
            let g = GraphBuilder::default();
            let wave = g.input("waveform", &[1, config.window_samples], DType::F32);
            let features = models::hubert_for_rvc(&g, &package, &wave, &precision, version)?;
            let frames = features.shape[1];
            g.mark("features", &features);
            drop(package);
            (compile(g, None)?, frames)
        };
        let rmvpe = {
            let package = vocal_model::load_cache_shared(&sources.rmvpe)?;
            let g = crate::pitch::build_graph(&package, &config)?;
            drop(package);
            CpuPitchStage::new(compile(g, Some(&hubert))?, config.f0.clone())
        };
        let synth = source.weights()?;
        let c = synth.validate_rvc_synth()?;
        let frames = (config.window_samples / 160)
            .min(2 * (hubert_frames + usize::from(config.append_hubert_frame)));
        if config.skip_head_frames >= frames {
            return Err(CpuError::Config(
                "Synth crop exceeds actual features".into(),
            ));
        }
        let g = GraphBuilder::default();
        let feats = g.input("feats", &[1, frames, feature_width], DType::F32);
        let pitch = g.input("pitch", &[1, frames], DType::I32);
        let pitchf = g.input("pitchf", &[1, frames], DType::F32);
        let length = g.input("p_len", &[1], DType::I32);
        let sid = g.input("sid", &[1], DType::I32);
        let crop = config.skip_head_frames;
        let rnd = g.input(
            "rnd",
            &[
                1,
                c.latent_channels as usize,
                frames - crop.saturating_sub(24),
            ],
            DType::F32,
        );
        let upsample = c.upsample_rates.iter().product::<u64>() as usize;
        let noise = g.input("nsf_noise", &[1, 1, (frames - crop) * upsample], DType::F32);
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
            &precision,
            false,
        )?;
        g.mark("audio", &audio);
        // Release the raw weights before packing and open the index only
        // after compilation scratch has been freed.
        drop(synth);
        let graph = compile(g, Some(&hubert))?;
        let index = source.index()?;
        if index
            .as_ref()
            .is_some_and(|index| index.is_empty() || index.dimensions() != feature_width)
        {
            return Err(CpuError::Config(
                "retrieval index dimensions disagree with RVC model version".into(),
            ));
        }
        let search = index
            .as_ref()
            .map(|ix| crate::retrieval::Search::new(ix, hubert_frames, &config, &hubert))
            .transpose()?;
        Ok(Self {
            search,
            config,
            sample_rate: c.sample_rate,
            frames,
            hubert_frames,
            latent_channels: c.latent_channels as usize,
            feature_width,
            uses_f0: c.uses_f0,
            upsample,
            speakers: c.speakers as usize,
            hubert,
            rmvpe,
            synth: graph,
            index,
            random: vec![0.; frames * c.latent_channels as usize],
            noise: vec![0.; frames * upsample],
            compact_random: Vec::new(),
            audio_workspace: Vec::new(),
            seed: 0x1234_5678_9abc_def0,
            matcher: PitchMatcher::default(),
            calibration_mask: Vec::with_capacity(frames + 1),
            calibration_fresh_samples: usize::MAX,
            calibration_skip_samples: 0,
            advance_noted: false,
            buffers: PipelineBuffers {
                features: vec![0.; hubert_frames * feature_width],
                pitchf: vec![0.; frames],
                feats: vec![0.; frames * feature_width],
                pitch_bytes: vec![0; frames * 4],
                ..PipelineBuffers::default()
            },
        })
    }
    pub fn reset_stream(&mut self) {
        self.matcher.reset();
        self.rmvpe.reset();
        self.calibration_fresh_samples = usize::MAX;
        self.advance_noted = false;
        self.calibration_skip_samples = 0;
    }

    pub fn reset_pitch_matching(&mut self) {
        self.reset_pitch_matching_with_pending_samples(0);
    }

    /// Unlock automatic pitch matching and skip `pending_samples_16k` already
    /// buffered by the caller prior to the recalibration request.
    pub fn reset_pitch_matching_with_pending_samples(&mut self, pending_samples_16k: usize) {
        self.matcher.reset();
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
        wave: &[f32],
        conversion: ConversionConfig,
        speaker: usize,
        debug: bool,
    ) -> Result<CpuPipelineOutput, CpuError> {
        let started = Instant::now();
        let mut random = std::mem::take(&mut self.random);
        let mut noise = std::mem::take(&mut self.noise);
        let skip = if debug {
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
        let result = self.process_inner(wave, conversion, speaker, &random, &noise, debug, false);
        self.random = random;
        self.noise = noise;
        result.map(|mut output| {
            output.total_ms = started.elapsed().as_secs_f64() * 1000.;
            output
        })
    }
    pub fn process_exact(
        &mut self,
        wave: &[f32],
        conversion: ConversionConfig,
        speaker: usize,
        random: &[f32],
        noise: &[f32],
        debug: bool,
    ) -> Result<CpuPipelineOutput, CpuError> {
        self.process_inner(wave, conversion, speaker, random, noise, debug, true)
    }
    #[allow(clippy::too_many_arguments)]
    fn process_inner(
        &mut self,
        wave: &[f32],
        conversion: ConversionConfig,
        speaker: usize,
        random: &[f32],
        noise: &[f32],
        debug: bool,
        validate_prng: bool,
    ) -> Result<CpuPipelineOutput, CpuError> {
        conversion
            .validate()
            .map_err(|e| CpuError::Config(e.to_string()))?;
        if wave.len() != self.config.window_samples
            || speaker >= self.speakers
            || random.len() != self.frames * self.latent_channels
            || noise.len() != self.frames * self.upsample
            || wave.iter().any(|x| !x.is_finite())
            || (validate_prng && random.iter().chain(noise).any(|x| !x.is_finite()))
            || (conversion.index_ratio > 0. && self.index.is_none())
        {
            return Err(CpuError::Config(
                "invalid waveform, random tensors, speaker or unavailable retrieval".into(),
            ));
        }
        if !self.advance_noted {
            self.note_streaming_advance_samples(wave.len());
        }
        self.advance_noted = false;
        let start = Instant::now();
        let stage = Instant::now();
        self.hubert.run_f32_into(
            &[("waveform", bytes(wave))],
            "features",
            &mut self.buffers.raw,
        )?;
        let feature_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        self.rmvpe.run(wave, &mut self.buffers.f0)?;
        let pitch_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        let PipelineBuffers {
            raw,
            features,
            f0,
            pitchf,
            feats,
            pitch_bytes,
        } = &mut self.buffers;
        let retrieval_active = self.index.is_some() && conversion.index_ratio > 0.;
        if let Some(index) = &self.index
            && conversion.index_ratio > 0.
        {
            features.copy_from_slice(raw);
            self.search
                .as_mut()
                .expect("search prepared with index")
                .blend(&mut self.hubert, index, features, conversion.index_ratio)?;
        }
        let retrieval_ms = stage.elapsed().as_secs_f64() * 1000.;
        let stage = Instant::now();
        let streaming = self.config.append_hubert_frame;
        let semitones = if streaming {
            let aligned = &f0[..self.frames.min(f0.len())];
            vocal_types::compute_pitch_calibration_mask_into(
                wave,
                aligned.len(),
                &mut self.calibration_mask,
            );
            let stale_samples = wave.len().saturating_sub(self.calibration_fresh_samples);
            let min_frame = stale_samples
                .div_ceil(vocal_types::PITCH_CALIBRATION_FRAME_SAMPLES)
                .min(aligned.len());
            self.calibration_mask[..min_frame].fill(0.0);
            self.matcher.resolve_masked(
                aligned,
                &self.calibration_mask,
                conversion.auto_pitch,
                conversion.pitch_semitones,
                true,
            )
        } else {
            self.matcher
                .resolve(f0, conversion.auto_pitch, conversion.pitch_semitones, false)
        };
        let shift = 2f32.powf(semitones / 12.);
        for (dst, src) in pitchf.iter_mut().zip(&f0[..self.frames]) {
            *dst = src * shift;
        }
        coarse_pitch_into(pitchf, pitch_bytes);
        let source_features: &[f32] = if retrieval_active { features } else { raw };
        let w = self.feature_width;
        for frame in 0..self.frames {
            let src = (frame / 2).min(self.hubert_frames - 1) * w;
            let dst_slice = &mut feats[frame * w..(frame + 1) * w];
            if retrieval_active && self.uses_f0 && pitchf[frame] == 0. && conversion.protect < 0.5 {
                let amount = conversion.protect;
                let keep = 1. - amount;
                for ((dst, &feat), &orig) in dst_slice
                    .iter_mut()
                    .zip(&features[src..src + w])
                    .zip(&raw[src..src + w])
                {
                    *dst = feat * amount + orig * keep;
                }
            } else {
                dst_slice.copy_from_slice(&source_features[src..src + w]);
            }
        }
        let p_len = (self.frames as i32).to_le_bytes();
        let sid = (speaker as i32).to_le_bytes();
        let crop = self.config.skip_head_frames;
        let compact = vocal_types::excitation::packed_tail(
            random,
            self.frames,
            crop.saturating_sub(24),
            &mut self.compact_random,
        );
        let all_bindings = [
            ("feats", bytes(feats)),
            ("pitch", pitch_bytes.as_slice()),
            ("pitchf", bytes(pitchf)),
            ("p_len", &p_len),
            ("sid", &sid),
            ("rnd", bytes(compact)),
            ("nsf_noise", bytes(&noise[crop * self.upsample..])),
        ];
        let mut active_bindings = [("", &[][..]); 7];
        let mut binding_count = 0;
        for (name, data) in all_bindings {
            if self.synth.input_names().any(|n| n == name) {
                active_bindings[binding_count] = (name, data);
                binding_count += 1;
            }
        }
        let mut audio = std::mem::take(&mut self.audio_workspace);
        self.synth
            .run_f32_into(&active_bindings[..binding_count], "audio", &mut audio)?;
        if audio.iter().any(|x| !x.is_finite()) {
            return Err(CpuError::Runtime("non-finite Synth audio".into()));
        }
        let synth_ms = stage.elapsed().as_secs_f64() * 1000.;
        self.rmvpe.commit();
        let mut trace = std::collections::BTreeMap::new();
        if debug {
            for (name, data) in [
                ("hubert_raw", raw.as_slice()),
                ("hubert_features", features.as_slice()),
                ("rmvpe_pitchf", self.rmvpe.raw(f0)),
                ("feats", feats.as_slice()),
                ("pitchf", pitchf.as_slice()),
                ("synth_random", random),
                ("synth_noise", noise),
                ("audio", &audio),
            ] {
                trace.insert(name.into(), bytes(data).to_vec());
            }
            trace.insert("pitch".into(), pitch_bytes.clone());
            if let Some(history) = self.rmvpe.history() {
                trace.insert("f0_cache".into(), bytes(history).to_vec());
            }
        }
        let timings = [
            ("hubert", self.hubert.timings()),
            ("rmvpe", self.rmvpe.graph.timings()),
            ("synth", self.synth.timings()),
        ]
        .into_iter()
        .flat_map(|(stage, timings)| {
            timings.into_iter().map(move |mut timing| {
                timing.stage = stage.into();
                timing
            })
        })
        .collect();
        Ok(CpuPipelineOutput {
            audio,
            feature_ms,
            pitch_ms,
            retrieval_ms,
            synth_ms,
            total_ms: start.elapsed().as_secs_f64() * 1000.,
            debug: trace,
            timings,
        })
    }
}
fn coarse_pitch_into(f0: &[f32], destination: &mut [u8]) {
    let min = 1127. * (50f32 / 700.).ln_1p();
    let max = 1127. * (1100f32 / 700.).ln_1p();
    for (hz, bytes) in f0.iter().zip(destination.as_chunks_mut::<4>().0) {
        let pitch = ((1127. * (1. + hz / 700.).ln() - min) * (254. / (max - min)) + 1.)
            .clamp(1., 255.)
            .round_ties_even() as i32;
        bytes.copy_from_slice(&pitch.to_le_bytes());
    }
}
