use crate::{AudioDirection, AudioLatencyStats, FrameSlip, StreamConfig};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::{Duration, Instant};
use windows::Win32::Media::Audio::IAudioClock;

#[derive(Debug, Default)]
pub(super) struct ClockDriftState {
    capture_ppm: AtomicI64,
    render_ppm: AtomicI64,
    capture_valid: AtomicBool,
    render_valid: AtomicBool,
}

impl ClockDriftState {
    fn store(&self, direction: AudioDirection, ppm: Option<i64>) {
        let (estimate, valid) = match direction {
            AudioDirection::Capture => (&self.capture_ppm, &self.capture_valid),
            AudioDirection::Render => (&self.render_ppm, &self.render_valid),
        };
        if let Some(ppm) = ppm {
            estimate.store(ppm, Ordering::Relaxed);
        }
        valid.store(ppm.is_some(), Ordering::Release);
    }

    pub(super) fn differential_ppm(&self) -> Option<i64> {
        if !self.capture_valid.load(Ordering::Acquire) || !self.render_valid.load(Ordering::Acquire)
        {
            return None;
        }
        Some(
            self.capture_ppm
                .load(Ordering::Relaxed)
                .saturating_sub(self.render_ppm.load(Ordering::Relaxed)),
        )
    }
}

#[derive(Debug)]
pub(super) struct DeviceClockEstimator {
    anchor_position: u64,
    anchor_qpc: u64,
    drift_ppm: Option<i64>,
    last_sample: Instant,
}

impl Default for DeviceClockEstimator {
    fn default() -> Self {
        Self {
            anchor_position: 0,
            anchor_qpc: 0,
            drift_ppm: None,
            last_sample: Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
        }
    }
}

impl DeviceClockEstimator {
    fn observe(&mut self, position: u64, qpc_100ns: u64, sample_rate: u32) -> Option<i64> {
        if qpc_100ns == 0 || sample_rate == 0 {
            return self.drift_ppm;
        }
        if self.anchor_qpc == 0 || qpc_100ns < self.anchor_qpc || position < self.anchor_position {
            self.drift_ppm = None;
            self.anchor_position = position;
            self.anchor_qpc = qpc_100ns;
            return self.drift_ppm;
        }
        if qpc_100ns > self.anchor_qpc
            && qpc_100ns - self.anchor_qpc >= 10_000_000
            && position >= self.anchor_position
        {
            let elapsed_100ns = (qpc_100ns - self.anchor_qpc) as f64;
            let expected = elapsed_100ns * f64::from(sample_rate) / 10_000_000.0;
            if expected > 0.0 {
                let actual = (position - self.anchor_position) as f64;
                let ppm = ((actual - expected) * 1_000_000.0 / expected).round();
                // Reject outlier driver/sleep jumps (>2000 ppm) by re-anchoring
                // without polluting the drift estimate.
                if ppm.is_finite() && ppm.abs() <= 2_000.0 {
                    self.drift_ppm = Some(ppm as i64);
                }
            }
            self.anchor_position = position;
            self.anchor_qpc = qpc_100ns;
        }
        self.drift_ppm
    }

    fn should_sample(&mut self) -> bool {
        if self.last_sample.elapsed() < Duration::from_millis(250) {
            return false;
        }
        self.last_sample = Instant::now();
        true
    }
}

#[derive(Debug)]
pub(super) struct AudioDriftController {
    sample_rate: u32,
    target_queue_blocks: usize,
    phase_frames: f64,
    last_tick: Instant,
}

impl AudioDriftController {
    pub(super) fn new(config: StreamConfig) -> Self {
        Self {
            sample_rate: config.format.sample_rate,
            target_queue_blocks: config.queue_blocks.saturating_div(2).max(1),
            phase_frames: 0.0,
            last_tick: Instant::now(),
        }
    }

    pub(super) fn next_slip(
        &mut self,
        queued_blocks: usize,
        source_available: bool,
        differential_ppm: Option<i64>,
    ) -> FrameSlip {
        let now = Instant::now();
        let elapsed = now
            .saturating_duration_since(self.last_tick)
            .as_secs_f64()
            .min(1.0);
        self.last_tick = now;
        if !source_available {
            // Underflow breaks the source timeline. Accumulated correction
            // cannot be applied to the first frames after data resumes.
            self.phase_frames = 0.0;
            return FrameSlip::None;
        }
        if let Some(ppm) = differential_ppm {
            self.phase_frames += (ppm as f64) * f64::from(self.sample_rate) * elapsed / 1_000_000.0;
        } else if queued_blocks >= self.target_queue_blocks.saturating_add(1) {
            // Driver clock services are optional. Queue residency is a safe
            // coarse fallback when one endpoint does not expose IAudioClock.
            self.phase_frames += f64::from(self.sample_rate) * elapsed * 0.0001;
        } else if queued_blocks < self.target_queue_blocks && queued_blocks > 0 {
            self.phase_frames -= f64::from(self.sample_rate) * elapsed * 0.0001;
        }
        // Bound accumulated slip debt so transient stalls never trigger a long
        // burst of frame drops/duplications.
        self.phase_frames = self.phase_frames.clamp(-2.0, 2.0);
        if self.phase_frames >= 1.0 && queued_blocks > 0 {
            self.phase_frames -= 1.0;
            FrameSlip::Drop
        } else if self.phase_frames <= -1.0
            && queued_blocks <= self.target_queue_blocks.saturating_add(2)
        {
            self.phase_frames += 1.0;
            FrameSlip::Duplicate
        } else {
            FrameSlip::None
        }
    }
}

pub(super) struct DeviceClock {
    interface: IAudioClock,
    pub(super) ticks_per_second: std::num::NonZeroU64,
}

impl DeviceClock {
    pub(super) fn new(interface: IAudioClock) -> Option<Self> {
        let ticks_per_second =
            std::num::NonZeroU64::new(unsafe { interface.GetFrequency() }.ok()?)?;
        Some(Self {
            interface,
            ticks_per_second,
        })
    }
}

fn clock_frames(ticks: u64, ticks_per_second: std::num::NonZeroU64, sample_rate: u32) -> u64 {
    let frames = u128::from(ticks) * u128::from(sample_rate) / u128::from(ticks_per_second.get());
    u64::try_from(frames).unwrap_or(u64::MAX)
}

pub(super) fn sample_device_clock(
    clock: Option<&DeviceClock>,
    direction: AudioDirection,
    latency: Option<&AudioLatencyStats>,
    sample_rate: u32,
    estimator: &mut DeviceClockEstimator,
    state: &ClockDriftState,
) {
    let Some(clock) = clock else {
        return;
    };
    if !estimator.should_sample() {
        return;
    }
    let mut position = 0_u64;
    let mut qpc = 0_u64;
    if unsafe { clock.interface.GetPosition(&mut position, Some(&mut qpc)) }.is_ok() {
        let position = clock_frames(position, clock.ticks_per_second, sample_rate);
        state.store(direction, estimator.observe(position, qpc, sample_rate));
        if let Some(latency) = latency {
            latency.record_device_clock(direction, position, qpc, sample_rate);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vocal_types::AudioFormat;

    fn config() -> StreamConfig {
        StreamConfig {
            format: AudioFormat::MONO_48K,
            block_frames: 480,
            queue_blocks: 3,
        }
    }

    #[test]
    fn byte_clock_positions_convert_to_audio_frames() {
        let frequency = std::num::NonZeroU64::new(48_000 * 8).unwrap();
        assert_eq!(clock_frames(48_005 * 8, frequency, 48_000), 48_005);
    }

    #[test]
    fn clock_estimator_reports_rate_error_over_a_long_window() {
        let mut estimator = DeviceClockEstimator::default();
        assert_eq!(estimator.observe(0, 1_000_000, 48_000), None);
        // One second of QPC with five extra frames is approximately +104 ppm.
        let ppm = estimator.observe(48_005, 11_000_000, 48_000).unwrap();
        assert!((ppm - 104).abs() <= 1, "ppm={ppm}");
    }

    #[test]
    fn capture_ahead_drops_and_render_ahead_duplicates() {
        let mut controller = AudioDriftController::new(config());
        controller.last_tick = Instant::now() - Duration::from_secs(1);
        assert_eq!(controller.next_slip(1, true, Some(100)), FrameSlip::Drop);

        let mut controller = AudioDriftController::new(config());
        controller.last_tick = Instant::now() - Duration::from_secs(1);
        assert_eq!(
            controller.next_slip(1, true, Some(-100)),
            FrameSlip::Duplicate
        );
    }

    #[test]
    fn underflow_discards_phase_and_restarts_without_a_correction_burst() {
        let mut controller = AudioDriftController::new(config());
        controller.last_tick = Instant::now() - Duration::from_secs(1);
        controller.phase_frames = 7.0;
        assert_eq!(controller.next_slip(0, false, Some(500)), FrameSlip::None);
        assert_eq!(controller.next_slip(1, true, Some(0)), FrameSlip::None);
    }

    #[test]
    fn queue_fallback_is_conservative_and_never_slips_without_source() {
        let mut controller = AudioDriftController::new(config());
        controller.last_tick = Instant::now() - Duration::from_secs(1);
        assert_eq!(controller.next_slip(2, true, None), FrameSlip::Drop);

        let mut controller = AudioDriftController::new(config());
        controller.last_tick = Instant::now() - Duration::from_secs(1);
        assert_eq!(controller.next_slip(0, false, None), FrameSlip::None);
    }
}
