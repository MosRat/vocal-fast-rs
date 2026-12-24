//! Lock-free live conversion controls shared between frontend control threads,
//! the model worker thread, and real-time host audio callbacks.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};

use vocal_types::{AutoPitchConfig, ConversionConfig, TypesError};

#[repr(align(64))]
struct CachePaddedBool(AtomicBool);

#[derive(Default)]
struct Recalibration {
    reader: Option<vocal_audio::ClaimedSequenceReader>,
    boundary: Option<u64>,
    pending: bool,
    binding: u64,
}

pub(crate) struct CaptureBinding(SessionControls, u64);
impl Drop for CaptureBinding {
    fn drop(&mut self) {
        let mut state = self
            .0
            .inner
            .recalibration
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if state.binding == self.1 {
            state.reader = None;
            state.boundary = None;
            state.pending = false;
        }
    }
}

struct ControlsInner {
    recalibration: Mutex<Recalibration>,
    /// Even sequence means a consistent snapshot is available; odd means a
    /// control-thread writer is mid-update. Readers spin only across a handful
    /// of atomic stores and never take a lock.
    seq: AtomicU64,
    revision: AtomicU64,
    recalibrate_pitch_generation: AtomicU64,
    writer_lock: Mutex<()>,
    pitch_semitones: AtomicU32,
    auto_pitch_enabled: AtomicBool,
    auto_pitch_target_hz: AtomicU32,
    index_ratio: AtomicU32,
    protect: AtomicU32,
    rms_mix_rate: AtomicU32,
    response_threshold_db: AtomicU32,
    /// Isolated on its own cache line so real-time audio callbacks reading
    /// `is_bypassed()` never false-share with parameter writes.
    bypass: CachePaddedBool,
}

/// Cheaply clonable handle for lock-free live conversion parameter updates.
///
/// The audio callback and model worker read via [`Self::get`] and
/// [`Self::is_bypassed`] without locks or allocations. Frontend control threads
/// update parameters via [`Self::set`] and [`Self::set_bypass`].
#[derive(Clone)]
pub struct SessionControls {
    inner: Arc<ControlsInner>,
}

impl std::fmt::Debug for SessionControls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionControls")
            .field("conversion", &self.get())
            .field("bypass", &self.is_bypassed())
            .field("revision", &self.revision())
            .finish()
    }
}

impl Default for SessionControls {
    fn default() -> Self {
        Self::new(ConversionConfig::default()).expect("default ConversionConfig is valid")
    }
}

impl SessionControls {
    pub fn new(config: ConversionConfig) -> Result<Self, TypesError> {
        config.validate()?;
        Ok(Self {
            inner: Arc::new(ControlsInner {
                recalibration: Mutex::default(),
                seq: AtomicU64::new(0),
                revision: AtomicU64::new(0),
                recalibrate_pitch_generation: AtomicU64::new(0),
                writer_lock: Mutex::new(()),
                pitch_semitones: AtomicU32::new(config.pitch_semitones.to_bits()),
                auto_pitch_enabled: AtomicBool::new(config.auto_pitch.enabled),
                auto_pitch_target_hz: AtomicU32::new(config.auto_pitch.target_hz.to_bits()),
                index_ratio: AtomicU32::new(config.index_ratio.to_bits()),
                protect: AtomicU32::new(config.protect.to_bits()),
                rms_mix_rate: AtomicU32::new(config.rms_mix_rate.to_bits()),
                response_threshold_db: AtomicU32::new(config.response_threshold_db.to_bits()),
                bypass: CachePaddedBool(AtomicBool::new(false)),
            }),
        })
    }

    /// Lock-free, allocation-free consistent read of the current conversion
    /// parameters. Safe to call on the model worker or real-time audio thread.
    pub fn get(&self) -> ConversionConfig {
        let inner = &self.inner;
        let mut spins = 0_u32;
        loop {
            let start = inner.seq.load(Ordering::Acquire);
            if start & 1 != 0 {
                spins = spins.saturating_add(1);
                if spins <= 16 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
                continue;
            }
            let pitch_semitones = f32::from_bits(inner.pitch_semitones.load(Ordering::Relaxed));
            let auto_pitch_enabled = inner.auto_pitch_enabled.load(Ordering::Relaxed);
            let auto_pitch_target_hz =
                f32::from_bits(inner.auto_pitch_target_hz.load(Ordering::Relaxed));
            let index_ratio = f32::from_bits(inner.index_ratio.load(Ordering::Relaxed));
            let protect = f32::from_bits(inner.protect.load(Ordering::Relaxed));
            let rms_mix_rate = f32::from_bits(inner.rms_mix_rate.load(Ordering::Relaxed));
            let response_threshold_db =
                f32::from_bits(inner.response_threshold_db.load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            let end = inner.seq.load(Ordering::Relaxed);
            if start == end {
                return ConversionConfig {
                    pitch_semitones,
                    auto_pitch: AutoPitchConfig {
                        enabled: auto_pitch_enabled,
                        target_hz: auto_pitch_target_hz,
                    },
                    index_ratio,
                    protect,
                    rms_mix_rate,
                    response_threshold_db,
                };
            }
            spins = spins.saturating_add(1);
            if spins <= 16 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Validate and atomically publish new conversion parameters for the next
    /// inference batch. Returns the new monotonic revision counter.
    pub fn set(&self, config: ConversionConfig) -> Result<u64, TypesError> {
        config.validate()?;
        let inner = &self.inner;
        let _guard = inner
            .writer_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let seq = inner.seq.load(Ordering::Relaxed);
        inner.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        inner
            .pitch_semitones
            .store(config.pitch_semitones.to_bits(), Ordering::Relaxed);
        inner
            .auto_pitch_enabled
            .store(config.auto_pitch.enabled, Ordering::Relaxed);
        inner
            .auto_pitch_target_hz
            .store(config.auto_pitch.target_hz.to_bits(), Ordering::Relaxed);
        inner
            .index_ratio
            .store(config.index_ratio.to_bits(), Ordering::Relaxed);
        inner
            .protect
            .store(config.protect.to_bits(), Ordering::Relaxed);
        inner
            .rms_mix_rate
            .store(config.rms_mix_rate.to_bits(), Ordering::Relaxed);
        inner
            .response_threshold_db
            .store(config.response_threshold_db.to_bits(), Ordering::Relaxed);
        inner.seq.store(seq.wrapping_add(2), Ordering::Release);
        Ok(inner
            .revision
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1))
    }

    pub fn is_bypassed(&self) -> bool {
        self.inner.bypass.0.load(Ordering::Acquire)
    }

    pub fn set_bypass(&self, bypassed: bool) {
        self.inner.bypass.0.store(bypassed, Ordering::Release);
    }

    pub fn revision(&self) -> u64 {
        self.inner.revision.load(Ordering::Acquire)
    }

    /// Snapshot the capture horizon under the control lock. Audio callbacks
    /// only publish the atomic producer horizon and never take this lock.
    pub fn request_pitch_recalibration(&self) -> u64 {
        let mut state = self
            .inner
            .recalibration
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.boundary = state
            .reader
            .as_ref()
            .map(|reader| reader.claimed_sequence());
        state.pending = true;
        self.inner
            .recalibrate_pitch_generation
            .fetch_add(1, Ordering::Release)
            .wrapping_add(1)
    }

    pub(crate) fn bind_capture(
        &self,
        reader: vocal_audio::ClaimedSequenceReader,
    ) -> (CaptureBinding, u64) {
        let mut state = self
            .inner
            .recalibration
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.binding = state.binding.wrapping_add(1);
        state.reader = Some(reader);
        state.boundary = None;
        let generation = self.pitch_recalibration_generation();
        (
            CaptureBinding(self.clone(), state.binding),
            generation.wrapping_sub(u64::from(state.pending)),
        )
    }

    pub(crate) fn recalibration_snapshot(&self) -> (u64, Option<u64>) {
        let mut state = self
            .inner
            .recalibration
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.pending = false;
        (self.pitch_recalibration_generation(), state.boundary)
    }

    pub fn pitch_recalibration_generation(&self) -> u64 {
        self.inner
            .recalibrate_pitch_generation
            .load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_horizon_is_frozen_on_request_and_unbound_on_exit() {
        let controls = SessionControls::default();
        let (mut producer, consumer) = vocal_audio::AudioRing::new(Default::default())
            .unwrap()
            .split();
        controls.request_pitch_recalibration();
        let (binding, seen) = controls.bind_capture(consumer.claimed_sequence_handle());
        assert_eq!(seen, 0);
        assert_eq!(controls.recalibration_snapshot(), (1, None));
        producer.claim_sequence_horizon(25);
        controls.request_pitch_recalibration();
        producer.claim_sequence_horizon(75);
        assert_eq!(controls.recalibration_snapshot(), (2, Some(25)));
        drop(binding);
        controls.request_pitch_recalibration();
        assert_eq!(controls.recalibration_snapshot(), (3, None));
    }

    #[test]
    fn validates_and_publishes_conversion_updates() {
        let controls = SessionControls::default();
        assert_eq!(controls.revision(), 0);
        assert!(!controls.is_bypassed());

        let updated = ConversionConfig {
            pitch_semitones: 6.5,
            auto_pitch: AutoPitchConfig {
                enabled: false,
                target_hz: 310.0,
            },
            index_ratio: 0.45,
            protect: 0.25,
            rms_mix_rate: 0.8,
            response_threshold_db: -42.0,
        };
        assert_eq!(controls.set(updated).unwrap(), 1);
        let read = controls.get();
        assert_eq!(read.pitch_semitones, 6.5);
        assert!(!read.auto_pitch.enabled);
        assert_eq!(read.auto_pitch.target_hz, 310.0);
        assert_eq!(read.index_ratio, 0.45);
        assert_eq!(read.protect, 0.25);
        assert_eq!(read.rms_mix_rate, 0.8);
        assert_eq!(read.response_threshold_db, -42.0);

        let invalid = ConversionConfig {
            pitch_semitones: f32::NAN,
            ..updated
        };
        assert!(controls.set(invalid).is_err());
        assert_eq!(controls.get().pitch_semitones, 6.5);
        assert_eq!(controls.revision(), 1);

        controls.set_bypass(true);
        assert!(controls.is_bypassed());
        assert_eq!(controls.pitch_recalibration_generation(), 0);
        assert_eq!(controls.request_pitch_recalibration(), 1);
        assert_eq!(controls.pitch_recalibration_generation(), 1);
    }
}
