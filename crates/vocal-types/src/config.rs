use serde::{Deserialize, Serialize};

use crate::{AudioFormat, TypesError};

/// Shared default for native graphs, the controller and its capability report.
/// Preserve the small-machine policy. On larger hosts leave at least six
/// logical processors outside the requested count and cap each pool at 12.
pub fn recommended_cpu_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| cpu_threads_for(n.get()))
}

fn cpu_threads_for(available: usize) -> usize {
    available.saturating_sub(6).clamp(6, 12).min(available)
}

#[test]
fn automatic_threads_scale_only_when_there_is_headroom() {
    for (available, expected) in [
        (1, 1),
        (4, 4),
        (6, 6),
        (8, 6),
        (12, 6),
        (14, 8),
        (16, 10),
        (20, 12),
        (64, 12),
    ] {
        assert_eq!(cpu_threads_for(available), expected);
    }
}

/// Match the input register before synthesis. Manual pitch remains additive.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AutoPitchConfig {
    pub enabled: bool,
    pub target_hz: f32,
}

impl Default for AutoPitchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            target_hz: 255.0,
        }
    }
}

impl AutoPitchConfig {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            target_hz: 255.0,
        }
    }

    pub fn validate(self) -> Result<(), TypesError> {
        if !self.target_hz.is_finite() || !(50.0..=1200.0).contains(&self.target_hz) {
            return Err(TypesError::InvalidConversion(
                "automatic pitch target must be finite and within [50, 1200] Hz",
            ));
        }
        Ok(())
    }
}

/// Silence gate threshold at or below which gating is disabled (-60 dBFS).
pub const RESPONSE_THRESHOLD_OFF_DB: f32 = -60.0;

/// Conversion controls shared by the audio, engine and CLI layers.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ConversionConfig {
    /// Pitch shift applied before coarse/continuous F0 generation.
    pub pitch_semitones: f32,
    pub auto_pitch: AutoPitchConfig,
    /// Blend ratio for the optional added index, in [0, 1].
    pub index_ratio: f32,
    /// Unvoiced feature protection ratio, in [0, 1].
    pub protect: f32,
    /// Output RMS mix ratio; 1 keeps synthesizer loudness, 0 follows input.
    pub rms_mix_rate: f32,
    /// Input silence gate threshold in dBFS, in [-60, 0]. Values at -60 dB disable gating.
    pub response_threshold_db: f32,
}

impl Default for ConversionConfig {
    fn default() -> Self {
        Self {
            pitch_semitones: 0.0,
            auto_pitch: AutoPitchConfig::default(),
            index_ratio: 0.0,
            protect: 0.33,
            rms_mix_rate: 1.0,
            response_threshold_db: RESPONSE_THRESHOLD_OFF_DB,
        }
    }
}

impl ConversionConfig {
    pub fn validate(self) -> Result<(), TypesError> {
        self.auto_pitch.validate()?;
        if !self.pitch_semitones.is_finite() || !(-96.0..=96.0).contains(&self.pitch_semitones) {
            return Err(TypesError::InvalidConversion(
                "pitch shift must be finite and within [-96, 96] semitones",
            ));
        }
        for (name, value) in [
            ("index ratio", self.index_ratio),
            ("protect ratio", self.protect),
            ("RMS mix rate", self.rms_mix_rate),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(TypesError::InvalidConversion(match name {
                    "index ratio" => "index ratio must be finite and within [0, 1]",
                    "protect ratio" => "protect ratio must be finite and within [0, 1]",
                    _ => "RMS mix rate must be finite and within [0, 1]",
                }));
            }
        }
        if !self.response_threshold_db.is_finite()
            || !(RESPONSE_THRESHOLD_OFF_DB..=0.0).contains(&self.response_threshold_db)
        {
            return Err(TypesError::InvalidConversion(
                "response threshold must be finite and within [-60, 0] dB",
            ));
        }
        Ok(())
    }
}

/// Application-level audio format and conversion defaults.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioProcessingConfig {
    pub input: AudioFormat,
    pub output: AudioFormat,
    pub conversion: ConversionConfig,
}

impl Default for AudioProcessingConfig {
    fn default() -> Self {
        Self {
            input: AudioFormat::MONO_16K,
            output: AudioFormat::MONO_16K,
            conversion: ConversionConfig::default(),
        }
    }
}

impl AudioProcessingConfig {
    pub fn validate(self) -> Result<(), TypesError> {
        self.input.validate()?;
        self.output.validate()?;
        self.conversion.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversion_response_threshold_defaults_off_and_validates_bounds() {
        let legacy: ConversionConfig = serde_json::from_str(
            r#"{"pitchSemitones":0,"indexRatio":0,"protect":0.33,"rmsMixRate":1}"#,
        )
        .unwrap();
        assert_eq!(legacy.response_threshold_db, RESPONSE_THRESHOLD_OFF_DB);
        legacy.validate().unwrap();

        for valid in [-60.0, -40.0, -0.5, 0.0] {
            let cfg = ConversionConfig {
                response_threshold_db: valid,
                ..ConversionConfig::default()
            };
            cfg.validate().unwrap();
        }
        for invalid in [-60.1, 0.1, f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            let cfg = ConversionConfig {
                response_threshold_db: invalid,
                ..ConversionConfig::default()
            };
            assert!(cfg.validate().is_err(), "expected {invalid} to be rejected");
        }
    }
}
