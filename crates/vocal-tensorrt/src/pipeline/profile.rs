use crate::{ConfigError, NativeBuildError};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RvcTrtProfile {
    /// Long-segment offline semantics: no appended feature or decoder tail.
    #[serde(default)]
    pub offline: bool,
    pub min_samples: i32,
    pub opt_samples: i32,
    pub max_samples: i32,
    pub min_hubert_frames: i32,
    pub opt_hubert_frames: i32,
    pub max_hubert_frames: i32,
    pub min_pitch_frames: i32,
    pub opt_pitch_frames: i32,
    pub max_pitch_frames: i32,
    pub min_rvc_frames: i32,
    pub opt_rvc_frames: i32,
    pub max_rvc_frames: i32,
    /// Synth execution profile. Realtime inference keeps the complete RVC
    /// context through the encoder/flow/decoder graph and crops the playable
    /// tail after the graph, matching the reference `skip_head`/
    /// `return_length` semantics. Keeping this profile in the full context
    /// domain also prevents a realtime plan from being tuned for a tail-only
    /// graph that is not numerically equivalent to RVC's pipeline.
    #[serde(default)]
    pub min_synth_frames: i32,
    #[serde(default)]
    pub opt_synth_frames: i32,
    #[serde(default)]
    pub max_synth_frames: i32,
}

/// The host-side realtime window used by the reference applications, expressed
/// at the RVC/HuBERT internal rate (16 kHz).  `chunk_samples_16k` is the audio
/// block that will be returned to the user; the other fields are context used
/// by the model and by the overlap joiner.  TensorRT receives their sum after
/// it has been rounded up to the 160-sample RVC hop.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RvcRealtimeConfig {
    pub chunk_samples_16k: usize,
    pub extra_samples_16k: usize,
    pub crossfade_samples_16k: usize,
    pub sola_search_samples_16k: usize,
}

impl RvcRealtimeConfig {
    pub const fn new(
        chunk_samples_16k: usize,
        extra_samples_16k: usize,
        crossfade_samples_16k: usize,
        sola_search_samples_16k: usize,
    ) -> Self {
        Self {
            chunk_samples_16k,
            extra_samples_16k,
            crossfade_samples_16k,
            sola_search_samples_16k,
        }
    }

    /// Convert a source-rate window to the internal 16 kHz domain.  The
    /// reference implementations use integer truncation for each component
    /// before they round the complete conversion window to a model hop.
    pub const fn from_source_samples(
        source_rate: usize,
        chunk_samples: usize,
        extra_samples: usize,
        crossfade_samples: usize,
        sola_search_samples: usize,
    ) -> Self {
        assert!(source_rate > 0);
        Self::new(
            chunk_samples * 16_000 / source_rate,
            extra_samples * 16_000 / source_rate,
            crossfade_samples * 16_000 / source_rate,
            sola_search_samples * 16_000 / source_rate,
        )
    }

    /// RVC requires an integral 10 ms (160 sample) feature hop.  This is the
    /// actual waveform length sent to HuBERT and RMVPE by the reference code.
    pub const fn inference_samples(self) -> usize {
        let total = self.chunk_samples_16k
            + self.extra_samples_16k
            + self.crossfade_samples_16k
            + self.sola_search_samples_16k;
        round_up_samples(total, RVC_HOP_SAMPLES)
    }

    /// RVC WebUI's current realtime GUI defaults (250 ms block, 50 ms
    /// crossfade, 2.5 s context and a 10 ms SOLA search at 16 kHz).
    pub const fn rvc_webui() -> Self {
        Self::new(4_000, 40_000, 800, 160)
    }

    /// The older `configs/config.json`/VST defaults (130/80/2000/10 ms).
    pub const fn rvc_webui_legacy() -> Self {
        Self::new(2_080, 32_000, 1_280, 160)
    }

    /// voice-changer's default 48 kHz callback (192 * 128 samples), 4096
    /// sample overlap/context and 12 ms SOLA search, after its 16 kHz RVC
    /// resample.  The per-component truncation mirrors `RVCr2.py`.
    pub const fn voice_changer() -> Self {
        Self::from_source_samples(48_000, 24_576, 4_096, 4_096, 576)
    }

    /// Applio's realtime UI defaults (250 ms, 50 ms, 2.5 s, 10 ms).  Its
    /// Python worker runs at 48 kHz before converting the complete window to
    /// 16 kHz, but the resulting internal values are the same as WebUI.
    pub const fn applio() -> Self {
        Self::rvc_webui()
    }
}

pub(super) const RVC_HOP_SAMPLES: usize = 160;
const fn round_up_samples(samples: usize, hop: usize) -> usize {
    if samples == 0 {
        0
    } else {
        samples.div_ceil(hop) * hop
    }
}

impl Default for RvcTrtProfile {
    fn default() -> Self {
        Self::reference()
    }
}

impl RvcTrtProfile {
    pub fn for_offline(samples: usize) -> Result<Self, NativeBuildError> {
        if !(4960..=800_000).contains(&samples) {
            return Err(NativeBuildError::Argument(
                "offline window must be in 4960..=800000 samples".into(),
            ));
        }
        let mut profile = Self::from_sample_points([samples; 3]);
        let frames = (samples / 160).min(profile.opt_hubert_frames as usize * 2) as i32;
        profile.offline = true;
        profile.min_rvc_frames = frames;
        profile.opt_rvc_frames = frames;
        profile.max_rvc_frames = frames;
        profile.min_synth_frames = frames;
        profile.opt_synth_frames = frames;
        profile.max_synth_frames = frames;
        profile.validate()?;
        Ok(profile)
    }
    /// Build an exact TensorRT profile for one application window.  Fixed
    /// profiles let TensorRT choose tactics and CUDA graphs for the shape that
    /// the host actually submits, while still allowing callers to construct a
    /// wider profile explicitly with [`Self::reference`].
    pub fn for_realtime(config: RvcRealtimeConfig) -> Self {
        Self::from_sample_points([
            config.inference_samples(),
            config.inference_samples(),
            config.inference_samples(),
        ])
    }

    /// Profile covering the three reference applications.  The points are
    /// intentionally the measured application windows, not powers of two:
    /// voice-changer 11200, the legacy WebUI 35520, and current WebUI/Applio
    /// 44960 internal samples.  The middle point is kept as TensorRT's `opt`
    /// shape so all three measured workloads are represented; use an exact
    /// preset for a fixed deployment when one shape should receive the tactic
    /// and CUDA-graph priority.
    pub fn reference() -> Self {
        Self::from_sample_points([
            RvcRealtimeConfig::voice_changer().inference_samples(),
            RvcRealtimeConfig::rvc_webui_legacy().inference_samples(),
            RvcRealtimeConfig::rvc_webui().inference_samples(),
        ])
    }

    pub fn voice_changer() -> Self {
        Self::for_realtime(RvcRealtimeConfig::voice_changer())
    }

    pub fn rvc_webui_legacy() -> Self {
        Self::for_realtime(RvcRealtimeConfig::rvc_webui_legacy())
    }

    pub fn rvc_webui() -> Self {
        Self::for_realtime(RvcRealtimeConfig::rvc_webui())
    }

    pub fn applio() -> Self {
        Self::for_realtime(RvcRealtimeConfig::applio())
    }

    /// Fixed 44960-sample profile used by the current RVC WebUI and Applio
    /// realtime windows. This explicit name is useful for deployment scripts
    /// that do not want to depend on an application label.
    pub fn realtime_44960() -> Self {
        Self::applio()
    }

    fn from_sample_points(samples: [usize; 3]) -> Self {
        let a = frame_shape(samples[0]);
        let o = frame_shape(samples[1]);
        let z = frame_shape(samples[2]);
        Self {
            offline: false,
            min_samples: samples[0] as i32,
            opt_samples: samples[1] as i32,
            max_samples: samples[2] as i32,
            min_hubert_frames: a.hubert as i32,
            opt_hubert_frames: o.hubert as i32,
            max_hubert_frames: z.hubert as i32,
            min_pitch_frames: a.pitch as i32,
            opt_pitch_frames: o.pitch as i32,
            max_pitch_frames: z.pitch as i32,
            min_rvc_frames: a.rvc as i32,
            opt_rvc_frames: o.rvc as i32,
            max_rvc_frames: z.rvc as i32,
            // Realtime and offline calls now use the same complete-context
            // Synth graph. The host adapter crops the generated audio after
            // inference, so all three profile points must describe the RVC
            // frame count rather than the publishable tail length.
            min_synth_frames: a.rvc as i32,
            opt_synth_frames: o.rvc as i32,
            max_synth_frames: z.rvc as i32,
        }
    }

    /// Previous broad profile retained for compatibility with older serialized
    /// pipeline manifests.  It is not derived from a reference application's
    /// realtime window and should only be selected explicitly.
    pub fn legacy() -> Self {
        Self {
            offline: false,
            min_samples: 3200,
            opt_samples: 6400,
            max_samples: 12800,
            min_hubert_frames: 8,
            opt_hubert_frames: 24,
            max_hubert_frames: 64,
            min_pitch_frames: 16,
            opt_pitch_frames: 41,
            max_pitch_frames: 81,
            min_rvc_frames: 8,
            opt_rvc_frames: 48,
            max_rvc_frames: 128,
            min_synth_frames: 8,
            opt_synth_frames: 48,
            max_synth_frames: 128,
        }
    }

    /// Select a profile with `VOCAL_TRT_PROFILE`.  Supported values are
    /// `voice_changer`, `rvc_webui_legacy`, `rvc_webui`, `applio`,
    /// `reference` (the default), and `legacy` (the old synthetic range).
    pub fn from_env() -> Self {
        crate::config::TensorRtConfig::from_env()
            .map(|config| config.profile)
            .unwrap_or_else(|_| Self::reference())
    }

    pub fn from_name(value: &str) -> Result<Self, ConfigError> {
        if value.eq_ignore_ascii_case("reference") {
            Ok(Self::reference())
        } else if value.eq_ignore_ascii_case("legacy") {
            Ok(Self::legacy())
        } else if value.eq_ignore_ascii_case("voice_changer")
            || value.eq_ignore_ascii_case("voice-changer")
            || value.eq_ignore_ascii_case("vc")
            || value.eq_ignore_ascii_case("11200")
            || value.eq_ignore_ascii_case("realtime_11200")
            || value.eq_ignore_ascii_case("fixed_11200")
        {
            Ok(Self::voice_changer())
        } else if value.eq_ignore_ascii_case("rvc_webui_legacy") {
            Ok(Self::rvc_webui_legacy())
        } else if value.eq_ignore_ascii_case("rvc_webui")
            || value.eq_ignore_ascii_case("rvc_webui_current")
            || value.eq_ignore_ascii_case("webui")
            || value.eq_ignore_ascii_case("rvc")
            || value.eq_ignore_ascii_case("44960")
            || value.eq_ignore_ascii_case("realtime_44960")
            || value.eq_ignore_ascii_case("fixed_44960")
        {
            Ok(Self::realtime_44960())
        } else if value.eq_ignore_ascii_case("applio") {
            Ok(Self::applio())
        } else {
            Err(ConfigError::InvalidProfile(value.to_owned()))
        }
    }

    pub fn validate(&self) -> Result<(), NativeBuildError> {
        for (name, min, opt, max) in [
            (
                "samples",
                self.min_samples,
                self.opt_samples,
                self.max_samples,
            ),
            (
                "HuBERT frames",
                self.min_hubert_frames,
                self.opt_hubert_frames,
                self.max_hubert_frames,
            ),
            (
                "pitch frames",
                self.min_pitch_frames,
                self.opt_pitch_frames,
                self.max_pitch_frames,
            ),
            (
                "RVC frames",
                self.min_rvc_frames,
                self.opt_rvc_frames,
                self.max_rvc_frames,
            ),
        ] {
            if min <= 0 || min > opt || opt > max {
                return Err(NativeBuildError::Argument(format!(
                    "invalid {name} profile"
                )));
            }
        }
        if (self.min_synth_frames != 0 || self.opt_synth_frames != 0 || self.max_synth_frames != 0)
            && (self.min_synth_frames <= 0
                || self.min_synth_frames > self.opt_synth_frames
                || self.opt_synth_frames > self.max_synth_frames)
        {
            return Err(NativeBuildError::Argument(
                "invalid Synth frame profile".into(),
            ));
        }
        for (name, samples) in [
            ("minimum", self.min_samples),
            ("optimum", self.opt_samples),
            ("maximum", self.max_samples),
        ] {
            if !self.offline && samples % RVC_HOP_SAMPLES as i32 != 0 {
                return Err(NativeBuildError::Argument(format!(
                    "{name} waveform sample profile {samples} is not aligned to the 160-sample RVC hop"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct FrameShape {
    pub(super) hubert: usize,
    pub(super) pitch: usize,
    pub(super) rvc: usize,
}

pub(super) fn frame_shape(samples: usize) -> FrameShape {
    let hubert = hubert_frames_for_samples(samples);
    let pitch = pitch_frames_for_samples(samples);
    FrameShape {
        hubert,
        pitch,
        // WebUI/Applio append the last HuBERT frame, interpolate by two, and
        // crop to waveform_len/160. Keep the profile at the actual p_len so
        // the native cache and Synth see the same sequence length.
        rvc: (samples / RVC_HOP_SAMPLES).min((hubert + 1) * 2).min(pitch),
    }
}

pub(super) fn hubert_frames_for_samples(samples: usize) -> usize {
    ((((samples / 80).saturating_sub(3) / 2).saturating_sub(1) / 2) + 1).max(1)
}

pub(super) fn pitch_frames_for_samples(samples: usize) -> usize {
    samples / RVC_HOP_SAMPLES + 1
}

pub(super) fn realtime_crop_for_samples(samples: usize, rvc_frames: usize) -> (usize, usize) {
    let config = match samples {
        11_200 => RvcRealtimeConfig::voice_changer(),
        35_520 => RvcRealtimeConfig::rvc_webui_legacy(),
        _ => RvcRealtimeConfig::applio(),
    };
    let skip_head = config.extra_samples_16k / RVC_HOP_SAMPLES;
    let return_frames = rvc_frames.saturating_sub(skip_head).max(1);
    (skip_head, return_frames)
}
