use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Which endpoint produced a profile sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioDirection {
    Capture,
    Render,
}

impl AudioDirection {
    const fn index(self) -> usize {
        match self {
            Self::Capture => 0,
            Self::Render => 1,
        }
    }
}

#[cfg(any(feature = "cpal-backend", all(windows, feature = "wasapi-backend")))]
pub(crate) fn record_callback_tick(
    latency: Option<&AudioLatencyStats>,
    last_callback: &mut Option<Instant>,
    expected: Duration,
    direction: AudioDirection,
) {
    let Some(latency) = latency else {
        return;
    };
    let now = Instant::now();
    if let Some(previous) = last_callback.replace(now) {
        latency.record_callback_period_for(
            direction,
            now.saturating_duration_since(previous),
            expected,
        );
    }
}

static PROFILE_EPOCH: OnceLock<Instant> = OnceLock::new();

fn profile_now_nanos() -> u64 {
    PROFILE_EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

/// Monotonic timestamp used only when an adapter opts into latency profiling.
/// Zero means that a slot is not timestamped, so the normal queue path keeps
/// the same memory and instruction footprint as before.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AudioTimestamp(u64);

impl AudioTimestamp {
    pub const ZERO: Self = Self(0);

    pub const fn is_set(self) -> bool {
        self.0 != 0
    }

    /// Account for a causal converter's group delay without manufacturing a
    /// timestamp for an unprofiled stream. An earlier source yields greater age.
    pub fn earlier_by(self, delay: Duration) -> Self {
        if !self.is_set() {
            return self;
        }
        Self(
            self.0
                .saturating_sub(delay.as_nanos().min(u64::MAX as u128) as u64)
                .max(1),
        )
    }

    pub fn later_by(self, offset: Duration) -> Self {
        if !self.is_set() {
            return self;
        }
        Self(
            self.0
                .saturating_add(offset.as_nanos().min(u64::MAX as u128) as u64),
        )
    }
}

/// Process-local monotonic clock for capture-to-render measurements.
#[derive(Clone, Debug)]
pub struct AudioClock {
    origin: Instant,
    #[cfg(windows)]
    qpc: Option<QpcOrigin>,
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
struct QpcOrigin {
    ticks: i64,
    frequency: i64,
}

impl Default for AudioClock {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioClock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
            #[cfg(windows)]
            qpc: query_qpc_origin(),
        }
    }

    pub fn now(&self) -> AudioTimestamp {
        let nanos = self
            .qpc_now_nanos()
            .unwrap_or_else(|| self.origin.elapsed().as_nanos().min(u64::MAX as u128));
        AudioTimestamp(nanos.max(1).min(u64::MAX as u128) as u64)
    }

    /// Convert the QPC timestamp returned by `IAudioCaptureClient::GetBuffer`
    /// to this process-local monotonic clock. WASAPI reports that value in
    /// 100 ns units. A packet with an invalid timestamp falls back to the
    /// host clock and is accounted for by the caller.
    #[cfg(windows)]
    pub fn from_wasapi_qpc(&self, qpc_100ns: u64) -> Option<AudioTimestamp> {
        let origin = self.qpc?;
        let qpc_100ns = i128::from(qpc_100ns);
        let origin_100ns = i128::from(origin.ticks)
            .checked_mul(10_000_000)?
            .checked_div(i128::from(origin.frequency))?;
        let elapsed_100ns = qpc_100ns.checked_sub(origin_100ns)?;
        if elapsed_100ns < 0 {
            return None;
        }
        let nanos = elapsed_100ns.checked_mul(100)?;
        u64::try_from(nanos)
            .ok()
            .map(|nanos| AudioTimestamp(nanos.max(1)))
    }

    #[cfg(not(windows))]
    pub fn from_wasapi_qpc(&self, _qpc_100ns: u64) -> Option<AudioTimestamp> {
        None
    }

    #[cfg(windows)]
    fn qpc_now_nanos(&self) -> Option<u128> {
        let origin = self.qpc?;
        let ticks = query_qpc_ticks()?;
        let elapsed = ticks.checked_sub(origin.ticks)?;
        if elapsed < 0 {
            return None;
        }
        u128::try_from(elapsed)
            .ok()?
            .checked_mul(1_000_000_000)
            .and_then(|nanos| nanos.checked_div(u128::try_from(origin.frequency).ok()?))
    }

    #[cfg(not(windows))]
    fn qpc_now_nanos(&self) -> Option<u128> {
        None
    }

    pub fn elapsed(&self, timestamp: AudioTimestamp) -> Option<Duration> {
        if !timestamp.is_set() {
            return None;
        }
        let now = self.now().0;
        now.checked_sub(timestamp.0).map(Duration::from_nanos)
    }

    pub fn elapsed_at(&self, timestamp: AudioTimestamp, now: AudioTimestamp) -> Option<Duration> {
        if !timestamp.is_set() {
            return None;
        }
        now.0.checked_sub(timestamp.0).map(Duration::from_nanos)
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct DirectionLatencyStats {
    callback_periods: AtomicU64,
    callback_total_nanos: AtomicU64,
    callback_jitter_max_nanos: AtomicU64,
    callback_jitter_buckets: [AtomicU64; 64],
    max_queue_blocks: AtomicU64,
    queue_overflows: AtomicU64,
    stale_drops: AtomicU64,
    max_endpoint_frames: AtomicU64,
    max_endpoint_nanos: AtomicU64,
    endpoint_capacity_frames: AtomicU64,
    endpoint_capacity_nanos: AtomicU64,
    endpoint_samples: AtomicU64,
    endpoint_buckets: [AtomicU64; 64],
    stream_latency_nanos: AtomicU64,
    stream_latency_valid: AtomicBool,
    wake_to_buffer_samples: AtomicU64,
    wake_to_buffer_total_nanos: AtomicU64,
    wake_to_buffer_max_nanos: AtomicU64,
    wake_to_buffer_buckets: [AtomicU64; 64],
    direct_blocks: AtomicU64,
    staged_blocks: AtomicU64,
    queue_last_nanos: AtomicU64,
    queue_last_depth: AtomicU64,
    queue_slope_milli_per_sec: AtomicI64,
    clock_samples: AtomicU64,
    clock_position: AtomicU64,
    clock_qpc: AtomicU64,
    clock_anchor_position: AtomicU64,
    clock_anchor_qpc: AtomicU64,
    clock_drift_ppm: AtomicI64,
    clock_drift_valid: AtomicBool,
}

impl Default for DirectionLatencyStats {
    fn default() -> Self {
        Self {
            callback_periods: AtomicU64::new(0),
            callback_total_nanos: AtomicU64::new(0),
            callback_jitter_max_nanos: AtomicU64::new(0),
            callback_jitter_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            max_queue_blocks: AtomicU64::new(0),
            queue_overflows: AtomicU64::new(0),
            stale_drops: AtomicU64::new(0),
            max_endpoint_frames: AtomicU64::new(0),
            max_endpoint_nanos: AtomicU64::new(0),
            endpoint_capacity_frames: AtomicU64::new(0),
            endpoint_capacity_nanos: AtomicU64::new(0),
            endpoint_samples: AtomicU64::new(0),
            endpoint_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            stream_latency_nanos: AtomicU64::new(0),
            stream_latency_valid: AtomicBool::new(false),
            wake_to_buffer_samples: AtomicU64::new(0),
            wake_to_buffer_total_nanos: AtomicU64::new(0),
            wake_to_buffer_max_nanos: AtomicU64::new(0),
            wake_to_buffer_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            direct_blocks: AtomicU64::new(0),
            staged_blocks: AtomicU64::new(0),
            queue_last_nanos: AtomicU64::new(0),
            queue_last_depth: AtomicU64::new(0),
            queue_slope_milli_per_sec: AtomicI64::new(0),
            clock_samples: AtomicU64::new(0),
            clock_position: AtomicU64::new(0),
            clock_qpc: AtomicU64::new(0),
            clock_anchor_position: AtomicU64::new(0),
            clock_anchor_qpc: AtomicU64::new(0),
            clock_drift_ppm: AtomicI64::new(0),
            clock_drift_valid: AtomicBool::new(false),
        }
    }
}

/// Lock-free aggregate for opt-in output age measurements.
#[derive(Debug)]
pub struct AudioLatencyStats {
    samples: AtomicU64,
    total_nanos: AtomicU64,
    last_nanos: AtomicU64,
    max_nanos: AtomicU64,
    underflow_samples: AtomicU64,
    timestamped_packets: AtomicU64,
    timestamp_errors: AtomicU64,
    discontinuities: AtomicU64,
    max_queue_blocks: AtomicU64,
    queue_overflows: AtomicU64,
    stale_drops: AtomicU64,
    max_endpoint_frames: AtomicU64,
    max_endpoint_nanos: AtomicU64,
    max_endpoint_capacity_frames: AtomicU64,
    max_endpoint_capacity_nanos: AtomicU64,
    endpoint_samples: AtomicU64,
    endpoint_buckets: [AtomicU64; 64],
    latency_buckets: [AtomicU64; 64],
    callback_periods: AtomicU64,
    callback_period_total_nanos: AtomicU64,
    callback_jitter_max_nanos: AtomicU64,
    callback_jitter_buckets: [AtomicU64; 64],
    direction_max_assembler_frames: AtomicU64,
    direction_max_drainer_frames: AtomicU64,
    directions: [DirectionLatencyStats; 2],
}

impl Default for AudioLatencyStats {
    fn default() -> Self {
        // Initialize the profiling epoch before callbacks are started so the
        // first real-time queue sample never performs OnceLock initialization.
        let _ = PROFILE_EPOCH.get_or_init(Instant::now);
        Self {
            samples: AtomicU64::new(0),
            total_nanos: AtomicU64::new(0),
            last_nanos: AtomicU64::new(0),
            max_nanos: AtomicU64::new(0),
            underflow_samples: AtomicU64::new(0),
            timestamped_packets: AtomicU64::new(0),
            timestamp_errors: AtomicU64::new(0),
            discontinuities: AtomicU64::new(0),
            max_queue_blocks: AtomicU64::new(0),
            queue_overflows: AtomicU64::new(0),
            stale_drops: AtomicU64::new(0),
            max_endpoint_frames: AtomicU64::new(0),
            max_endpoint_nanos: AtomicU64::new(0),
            max_endpoint_capacity_frames: AtomicU64::new(0),
            max_endpoint_capacity_nanos: AtomicU64::new(0),
            endpoint_samples: AtomicU64::new(0),
            endpoint_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            latency_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            callback_periods: AtomicU64::new(0),
            callback_period_total_nanos: AtomicU64::new(0),
            callback_jitter_max_nanos: AtomicU64::new(0),
            callback_jitter_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            direction_max_assembler_frames: AtomicU64::new(0),
            direction_max_drainer_frames: AtomicU64::new(0),
            directions: [
                DirectionLatencyStats::default(),
                DirectionLatencyStats::default(),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AudioLatencyDirectionSnapshot {
    pub callback_periods: u64,
    pub callback_period_mean: Option<Duration>,
    pub callback_jitter_max: Option<Duration>,
    pub callback_jitter_p50: Option<Duration>,
    pub callback_jitter_p95: Option<Duration>,
    pub callback_jitter_p99: Option<Duration>,
    pub callback_jitter_p999: Option<Duration>,
    pub max_queue_blocks: usize,
    pub queue_overflows: u64,
    pub stale_drops: u64,
    /// Queue depth slope in milli-blocks/second; positive means growth.
    pub queue_slope_milli_per_sec: i64,
    pub max_endpoint_frames: usize,
    pub max_endpoint_latency: Option<Duration>,
    /// Static endpoint buffer capacity reported by WASAPI.
    pub endpoint_capacity_frames: usize,
    pub endpoint_capacity_latency: Option<Duration>,
    pub endpoint_p50: Option<Duration>,
    pub endpoint_p95: Option<Duration>,
    pub endpoint_p99: Option<Duration>,
    pub endpoint_p999: Option<Duration>,
    pub max_assembler_frames: usize,
    pub max_drainer_frames: usize,
    pub direct_blocks: u64,
    pub staged_blocks: u64,
    pub direct_ratio_percent: Option<u32>,
    /// Static stream latency reported by `IAudioClient::GetStreamLatency`.
    pub stream_latency: Option<Duration>,
    /// Time from an audio event wake until the callback acquired its endpoint
    /// buffer. This is separate from the callback period and device padding.
    pub wake_to_buffer_samples: u64,
    pub wake_to_buffer_mean: Option<Duration>,
    pub wake_to_buffer_max: Option<Duration>,
    pub wake_to_buffer_p95: Option<Duration>,
    pub wake_to_buffer_p99: Option<Duration>,
    pub clock_samples: u64,
    pub clock_position_frames: u64,
    pub clock_qpc_100ns: u64,
    /// Estimated endpoint clock error relative to QPC, in parts per million.
    pub clock_drift_ppm: Option<i64>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AudioLatencySnapshot {
    pub samples: u64,
    pub last: Option<Duration>,
    pub max: Option<Duration>,
    pub mean: Option<Duration>,
    pub underflow_samples: u64,
    pub timestamped_packets: u64,
    pub timestamp_errors: u64,
    pub discontinuities: u64,
    pub max_queue_blocks: usize,
    pub queue_overflows: u64,
    pub stale_drops: u64,
    pub max_endpoint_frames: usize,
    pub max_endpoint_latency: Option<Duration>,
    pub endpoint_capacity_frames: usize,
    pub endpoint_capacity_latency: Option<Duration>,
    pub endpoint_p50: Option<Duration>,
    pub endpoint_p95: Option<Duration>,
    pub endpoint_p99: Option<Duration>,
    pub endpoint_p999: Option<Duration>,
    pub p50: Option<Duration>,
    pub p95: Option<Duration>,
    pub p99: Option<Duration>,
    pub p999: Option<Duration>,
    pub callback_periods: u64,
    pub callback_period_mean: Option<Duration>,
    pub callback_jitter_max: Option<Duration>,
    pub callback_jitter_p50: Option<Duration>,
    pub callback_jitter_p95: Option<Duration>,
    pub callback_jitter_p99: Option<Duration>,
    pub callback_jitter_p999: Option<Duration>,
    pub capture: AudioLatencyDirectionSnapshot,
    pub render: AudioLatencyDirectionSnapshot,
}

impl AudioLatencyStats {
    pub fn record(&self, latency: Duration) {
        let nanos = latency.as_nanos().min(u64::MAX as u128) as u64;
        saturating_add(&self.samples, 1);
        saturating_add(&self.total_nanos, nanos);
        self.last_nanos.store(nanos, Ordering::Relaxed);
        self.latency_buckets[latency_bucket(nanos)].fetch_add(1, Ordering::Relaxed);
        let mut max = self.max_nanos.load(Ordering::Relaxed);
        while nanos > max {
            match self.max_nanos.compare_exchange_weak(
                max,
                nanos,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => max = current,
            }
        }
    }

    pub fn record_underflow(&self, samples: usize) {
        saturating_add(
            &self.underflow_samples,
            samples.min(u64::MAX as usize) as u64,
        );
    }

    pub fn record_device_timestamp(&self, valid: bool) {
        if valid {
            saturating_add(&self.timestamped_packets, 1);
        } else {
            saturating_add(&self.timestamp_errors, 1);
        }
    }

    pub fn record_discontinuity(&self) {
        saturating_add(&self.discontinuities, 1);
    }

    pub fn record_queue_depth(&self, blocks: usize) {
        update_max(&self.max_queue_blocks, blocks.min(u64::MAX as usize) as u64);
    }

    pub fn record_queue_state(
        &self,
        queued_blocks: usize,
        high_water_blocks: usize,
        dropped_full: u64,
        dropped_stale: u64,
    ) {
        self.record_queue_depth(queued_blocks.max(high_water_blocks));
        update_max(&self.queue_overflows, dropped_full);
        update_max(&self.stale_drops, dropped_stale);
    }

    /// Record queue telemetry for one endpoint while retaining the aggregate
    /// counters used by the original profile API.
    pub fn record_queue_state_for(
        &self,
        direction: AudioDirection,
        queued_blocks: usize,
        high_water_blocks: usize,
        dropped_full: u64,
        dropped_stale: u64,
    ) {
        self.record_queue_state(
            queued_blocks,
            high_water_blocks,
            dropped_full,
            dropped_stale,
        );
        let dir = &self.directions[direction.index()];
        update_max(
            &dir.max_queue_blocks,
            queued_blocks.max(high_water_blocks).min(u64::MAX as usize) as u64,
        );
        update_max(&dir.queue_overflows, dropped_full);
        update_max(&dir.stale_drops, dropped_stale);

        let now = profile_now_nanos();
        let depth = queued_blocks.min(u64::MAX as usize) as u64;
        let previous_time = dir.queue_last_nanos.load(Ordering::Relaxed);
        if previous_time == 0 {
            dir.queue_last_depth.store(depth, Ordering::Relaxed);
            dir.queue_last_nanos.store(now, Ordering::Relaxed);
            return;
        }
        let elapsed = now.saturating_sub(previous_time);
        // A short interval is dominated by callback jitter. Only advance the
        // anchor once >= 50 ms has elapsed so the slope actually updates at
        // 5-20 ms callback periods without atomic swap churn on every callback.
        if elapsed >= 50_000_000 {
            let previous_depth = dir.queue_last_depth.load(Ordering::Relaxed);
            let delta = queued_blocks as i128 - previous_depth as i128;
            let slope = delta
                .saturating_mul(1_000_000_000_000_i128)
                .checked_div(elapsed as i128)
                .unwrap_or(0)
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            dir.queue_slope_milli_per_sec
                .store(slope, Ordering::Relaxed);
            dir.queue_last_depth.store(depth, Ordering::Relaxed);
            dir.queue_last_nanos.store(now, Ordering::Relaxed);
        }
    }

    pub fn record_endpoint(&self, queued_frames: usize, sample_rate: u32) {
        update_max(
            &self.max_endpoint_frames,
            queued_frames.min(u64::MAX as usize) as u64,
        );
        if sample_rate != 0 {
            let nanos = frames_to_nanos(queued_frames, sample_rate);
            update_max(&self.max_endpoint_nanos, nanos);
            saturating_add(&self.endpoint_samples, 1);
            self.endpoint_buckets[latency_bucket(nanos)].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record endpoint capacity without treating the static device buffer as
    /// a runtime padding sample.
    pub fn record_endpoint_capacity(&self, capacity_frames: usize, sample_rate: u32) {
        update_max(
            &self.max_endpoint_capacity_frames,
            capacity_frames.min(u64::MAX as usize) as u64,
        );
        if sample_rate != 0 {
            let nanos = frames_to_nanos(capacity_frames, sample_rate);
            update_max(&self.max_endpoint_capacity_nanos, nanos);
        }
    }

    pub fn record_endpoint_for(
        &self,
        direction: AudioDirection,
        queued_frames: usize,
        sample_rate: u32,
    ) {
        let frames_u64 = queued_frames.min(u64::MAX as usize) as u64;
        let dir = &self.directions[direction.index()];
        update_max(&self.max_endpoint_frames, frames_u64);
        update_max(&dir.max_endpoint_frames, frames_u64);
        if sample_rate != 0 {
            let nanos = frames_to_nanos(queued_frames, sample_rate);
            let bucket = latency_bucket(nanos);
            update_max(&self.max_endpoint_nanos, nanos);
            saturating_add(&self.endpoint_samples, 1);
            self.endpoint_buckets[bucket].fetch_add(1, Ordering::Relaxed);
            update_max(&dir.max_endpoint_nanos, nanos);
            saturating_add(&dir.endpoint_samples, 1);
            dir.endpoint_buckets[bucket].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_endpoint_capacity_for(
        &self,
        direction: AudioDirection,
        capacity_frames: usize,
        sample_rate: u32,
    ) {
        let frames_u64 = capacity_frames.min(u64::MAX as usize) as u64;
        let dir = &self.directions[direction.index()];
        update_max(&self.max_endpoint_capacity_frames, frames_u64);
        update_max(&dir.endpoint_capacity_frames, frames_u64);
        if sample_rate != 0 {
            let nanos = frames_to_nanos(capacity_frames, sample_rate);
            update_max(&self.max_endpoint_capacity_nanos, nanos);
            update_max(&dir.endpoint_capacity_nanos, nanos);
        }
    }

    /// Record the static stream latency reported by WASAPI in 100 ns units.
    pub fn record_stream_latency_for(&self, direction: AudioDirection, latency_hns: i64) {
        if latency_hns <= 0 {
            return;
        }
        let nanos = u64::try_from(latency_hns)
            .ok()
            .and_then(|value| value.checked_mul(100));
        let Some(nanos) = nanos else {
            return;
        };
        let dir = &self.directions[direction.index()];
        dir.stream_latency_nanos.store(nanos, Ordering::Relaxed);
        dir.stream_latency_valid.store(true, Ordering::Release);
    }

    pub fn record_wake_to_buffer_for(&self, direction: AudioDirection, latency: Duration) {
        let dir = &self.directions[direction.index()];
        let nanos = latency.as_nanos().min(u64::MAX as u128) as u64;
        saturating_add(&dir.wake_to_buffer_samples, 1);
        saturating_add(&dir.wake_to_buffer_total_nanos, nanos);
        update_max(&dir.wake_to_buffer_max_nanos, nanos);
        dir.wake_to_buffer_buckets[latency_bucket(nanos)].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_assembler_buffered(&self, frames: usize) {
        update_max(
            &self.direction_max_assembler_frames,
            frames.min(u64::MAX as usize) as u64,
        );
    }

    pub fn record_drainer_pending(&self, frames: usize) {
        update_max(
            &self.direction_max_drainer_frames,
            frames.min(u64::MAX as usize) as u64,
        );
    }

    pub fn record_block_path(&self, direction: AudioDirection, direct: bool) {
        let dir = &self.directions[direction.index()];
        let counter = if direct {
            &dir.direct_blocks
        } else {
            &dir.staged_blocks
        };
        saturating_add(counter, 1);
    }

    /// Record one event-to-event interval from a device callback thread.
    /// This is opt-in with the rest of the profile and uses a separate
    /// histogram from capture-to-render age so scheduling jitter is not hidden
    /// by queue residency.
    pub fn record_callback_period(&self, actual: Duration, expected: Duration) {
        self.record_callback_period_for(AudioDirection::Capture, actual, expected);
    }

    pub fn record_callback_period_for(
        &self,
        direction: AudioDirection,
        actual: Duration,
        expected: Duration,
    ) {
        self.record_period(&[direction], actual, expected);
    }

    /// Single-clock hosts have one callback, observed by both endpoints.
    pub fn record_duplex_period(&self, actual: Duration, expected: Duration) {
        self.record_period(
            &[AudioDirection::Capture, AudioDirection::Render],
            actual,
            expected,
        );
    }

    fn record_period(&self, directions: &[AudioDirection], actual: Duration, expected: Duration) {
        let actual_nanos = actual.as_nanos().min(u64::MAX as u128) as u64;
        let expected_nanos = expected.as_nanos().min(u64::MAX as u128) as u64;
        let jitter_nanos = actual_nanos.abs_diff(expected_nanos);
        let bucket = latency_bucket(jitter_nanos);
        saturating_add(&self.callback_periods, 1);
        saturating_add(&self.callback_period_total_nanos, actual_nanos);
        update_max(&self.callback_jitter_max_nanos, jitter_nanos);
        self.callback_jitter_buckets[bucket].fetch_add(1, Ordering::Relaxed);
        for direction in directions {
            let dir = &self.directions[direction.index()];
            saturating_add(&dir.callback_periods, 1);
            saturating_add(&dir.callback_total_nanos, actual_nanos);
            update_max(&dir.callback_jitter_max_nanos, jitter_nanos);
            dir.callback_jitter_buckets[bucket].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a device clock sample. `qpc_100ns` is the QPC value returned by
    /// WASAPI in 100 ns units. The rate estimate is independent of callback
    /// wakeups and exposes long-run capture/render drift.
    pub fn record_device_clock(
        &self,
        direction: AudioDirection,
        position_frames: u64,
        qpc_100ns: u64,
        sample_rate: u32,
    ) {
        if qpc_100ns == 0 || sample_rate == 0 {
            return;
        }
        let dir = &self.directions[direction.index()];
        dir.clock_position.store(position_frames, Ordering::Relaxed);
        dir.clock_qpc.store(qpc_100ns, Ordering::Relaxed);
        saturating_add(&dir.clock_samples, 1);
        let anchor_qpc = dir.clock_anchor_qpc.load(Ordering::Relaxed);
        let anchor_position = dir.clock_anchor_position.load(Ordering::Relaxed);
        if anchor_qpc == 0 || qpc_100ns < anchor_qpc || position_frames < anchor_position {
            dir.clock_drift_valid.store(false, Ordering::Relaxed);
            dir.clock_anchor_position
                .store(position_frames, Ordering::Relaxed);
            dir.clock_anchor_qpc.store(qpc_100ns, Ordering::Relaxed);
            return;
        }
        // Estimate over at least one second. Per-period integer frame deltas
        // are too quantized to be a useful ppm signal at a 10 ms period.
        if qpc_100ns > anchor_qpc
            && qpc_100ns - anchor_qpc >= 10_000_000
            && position_frames >= anchor_position
        {
            let frames = (position_frames - anchor_position) as f64;
            let elapsed_100ns = (qpc_100ns - anchor_qpc) as f64;
            let expected_frames = elapsed_100ns * f64::from(sample_rate) / 10_000_000.0;
            if expected_frames > 0.0 {
                let ppm = ((frames - expected_frames) * 1_000_000.0 / expected_frames).round();
                if ppm.is_finite() && ppm.abs() <= 2_000.0 {
                    dir.clock_drift_ppm.store(ppm as i64, Ordering::Relaxed);
                    dir.clock_drift_valid.store(true, Ordering::Release);
                }
            }
            dir.clock_anchor_position
                .store(position_frames, Ordering::Relaxed);
            dir.clock_anchor_qpc.store(qpc_100ns, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> AudioLatencySnapshot {
        let samples = self.samples.load(Ordering::Relaxed);
        let to_duration = |nanos| (samples > 0).then(|| Duration::from_nanos(nanos));
        AudioLatencySnapshot {
            samples,
            last: to_duration(self.last_nanos.load(Ordering::Relaxed)),
            max: to_duration(self.max_nanos.load(Ordering::Relaxed)),
            mean: (samples > 0).then(|| {
                Duration::from_nanos(
                    self.total_nanos
                        .load(Ordering::Relaxed)
                        .saturating_div(samples),
                )
            }),
            underflow_samples: self.underflow_samples.load(Ordering::Relaxed),
            timestamped_packets: self.timestamped_packets.load(Ordering::Relaxed),
            timestamp_errors: self.timestamp_errors.load(Ordering::Relaxed),
            discontinuities: self.discontinuities.load(Ordering::Relaxed),
            max_queue_blocks: self.max_queue_blocks.load(Ordering::Relaxed) as usize,
            queue_overflows: self.queue_overflows.load(Ordering::Relaxed),
            stale_drops: self.stale_drops.load(Ordering::Relaxed),
            max_endpoint_frames: self.max_endpoint_frames.load(Ordering::Relaxed) as usize,
            max_endpoint_latency: {
                let nanos = self.max_endpoint_nanos.load(Ordering::Relaxed);
                (nanos > 0).then(|| Duration::from_nanos(nanos))
            },
            endpoint_capacity_frames: self.max_endpoint_capacity_frames.load(Ordering::Relaxed)
                as usize,
            endpoint_capacity_latency: nonzero_duration(
                self.max_endpoint_capacity_nanos.load(Ordering::Relaxed),
            ),
            endpoint_p50: self.endpoint_percentile(50, 100),
            endpoint_p95: self.endpoint_percentile(95, 100),
            endpoint_p99: self.endpoint_percentile(99, 100),
            endpoint_p999: self.endpoint_percentile(999, 1000),
            p50: self.percentile(samples, 50, 100),
            p95: self.percentile(samples, 95, 100),
            p99: self.percentile(samples, 99, 100),
            p999: self.percentile(samples, 999, 1000),
            callback_periods: self.callback_periods.load(Ordering::Relaxed),
            callback_period_mean: {
                let periods = self.callback_periods.load(Ordering::Relaxed);
                (periods > 0).then(|| {
                    Duration::from_nanos(
                        self.callback_period_total_nanos
                            .load(Ordering::Relaxed)
                            .saturating_div(periods),
                    )
                })
            },
            callback_jitter_max: {
                let nanos = self.callback_jitter_max_nanos.load(Ordering::Relaxed);
                (nanos > 0).then(|| Duration::from_nanos(nanos))
            },
            callback_jitter_p50: self.callback_percentile(50, 100),
            callback_jitter_p95: self.callback_percentile(95, 100),
            callback_jitter_p99: self.callback_percentile(99, 100),
            callback_jitter_p999: self.callback_percentile(999, 1000),
            capture: self.direction_snapshot(AudioDirection::Capture),
            render: self.direction_snapshot(AudioDirection::Render),
        }
    }

    fn direction_snapshot(&self, direction: AudioDirection) -> AudioLatencyDirectionSnapshot {
        let dir = &self.directions[direction.index()];
        let periods = dir.callback_periods.load(Ordering::Relaxed);
        let endpoint_samples = dir.endpoint_samples.load(Ordering::Relaxed);
        let wake_samples = dir.wake_to_buffer_samples.load(Ordering::Relaxed);
        let direct = dir.direct_blocks.load(Ordering::Relaxed);
        let staged = dir.staged_blocks.load(Ordering::Relaxed);
        let total_blocks = direct.saturating_add(staged);
        AudioLatencyDirectionSnapshot {
            callback_periods: periods,
            callback_period_mean: (periods > 0).then(|| {
                Duration::from_nanos(
                    dir.callback_total_nanos
                        .load(Ordering::Relaxed)
                        .saturating_div(periods),
                )
            }),
            callback_jitter_max: nonzero_duration(
                dir.callback_jitter_max_nanos.load(Ordering::Relaxed),
            ),
            callback_jitter_p50: percentile_buckets(&dir.callback_jitter_buckets, periods, 50, 100),
            callback_jitter_p95: percentile_buckets(&dir.callback_jitter_buckets, periods, 95, 100),
            callback_jitter_p99: percentile_buckets(&dir.callback_jitter_buckets, periods, 99, 100),
            callback_jitter_p999: percentile_buckets(
                &dir.callback_jitter_buckets,
                periods,
                999,
                1000,
            ),
            max_queue_blocks: dir.max_queue_blocks.load(Ordering::Relaxed) as usize,
            queue_overflows: dir.queue_overflows.load(Ordering::Relaxed),
            stale_drops: dir.stale_drops.load(Ordering::Relaxed),
            queue_slope_milli_per_sec: dir.queue_slope_milli_per_sec.load(Ordering::Relaxed),
            max_endpoint_frames: dir.max_endpoint_frames.load(Ordering::Relaxed) as usize,
            max_endpoint_latency: nonzero_duration(dir.max_endpoint_nanos.load(Ordering::Relaxed)),
            endpoint_capacity_frames: dir.endpoint_capacity_frames.load(Ordering::Relaxed) as usize,
            endpoint_capacity_latency: nonzero_duration(
                dir.endpoint_capacity_nanos.load(Ordering::Relaxed),
            ),
            endpoint_p50: percentile_buckets(&dir.endpoint_buckets, endpoint_samples, 50, 100),
            endpoint_p95: percentile_buckets(&dir.endpoint_buckets, endpoint_samples, 95, 100),
            endpoint_p99: percentile_buckets(&dir.endpoint_buckets, endpoint_samples, 99, 100),
            endpoint_p999: percentile_buckets(&dir.endpoint_buckets, endpoint_samples, 999, 1000),
            max_assembler_frames: if direction == AudioDirection::Capture {
                self.direction_max_assembler_frames.load(Ordering::Relaxed) as usize
            } else {
                0
            },
            max_drainer_frames: if direction == AudioDirection::Render {
                self.direction_max_drainer_frames.load(Ordering::Relaxed) as usize
            } else {
                0
            },
            direct_blocks: direct,
            staged_blocks: staged,
            direct_ratio_percent: (total_blocks > 0).then(|| {
                direct
                    .saturating_mul(100)
                    .checked_div(total_blocks)
                    .unwrap_or(0) as u32
            }),
            stream_latency: dir
                .stream_latency_valid
                .load(Ordering::Acquire)
                .then(|| Duration::from_nanos(dir.stream_latency_nanos.load(Ordering::Relaxed))),
            wake_to_buffer_samples: wake_samples,
            wake_to_buffer_mean: (wake_samples > 0).then(|| {
                Duration::from_nanos(
                    dir.wake_to_buffer_total_nanos
                        .load(Ordering::Relaxed)
                        .saturating_div(wake_samples),
                )
            }),
            wake_to_buffer_max: nonzero_duration(
                dir.wake_to_buffer_max_nanos.load(Ordering::Relaxed),
            ),
            wake_to_buffer_p95: percentile_buckets(
                &dir.wake_to_buffer_buckets,
                wake_samples,
                95,
                100,
            ),
            wake_to_buffer_p99: percentile_buckets(
                &dir.wake_to_buffer_buckets,
                wake_samples,
                99,
                100,
            ),
            clock_samples: dir.clock_samples.load(Ordering::Relaxed),
            clock_position_frames: dir.clock_position.load(Ordering::Relaxed),
            clock_qpc_100ns: dir.clock_qpc.load(Ordering::Relaxed),
            clock_drift_ppm: dir
                .clock_drift_valid
                .load(Ordering::Acquire)
                .then(|| dir.clock_drift_ppm.load(Ordering::Relaxed)),
        }
    }

    fn endpoint_percentile(&self, numerator: u64, denominator: u64) -> Option<Duration> {
        let samples = self.endpoint_samples.load(Ordering::Relaxed);
        percentile_buckets(&self.endpoint_buckets, samples, numerator, denominator)
    }

    fn percentile(&self, samples: u64, numerator: u64, denominator: u64) -> Option<Duration> {
        if samples == 0 {
            return None;
        }
        let target = samples
            .saturating_mul(numerator)
            .saturating_add(denominator - 1)
            / denominator;
        let mut cumulative = 0_u64;
        for (index, bucket) in self.latency_buckets.iter().enumerate() {
            cumulative = cumulative.saturating_add(bucket.load(Ordering::Relaxed));
            if cumulative >= target {
                return Some(Duration::from_nanos(bucket_upper_nanos(index)));
            }
        }
        Some(Duration::from_nanos(u64::MAX))
    }

    fn callback_percentile(&self, numerator: u64, denominator: u64) -> Option<Duration> {
        let samples = self.callback_periods.load(Ordering::Relaxed);
        if samples == 0 {
            return None;
        }
        let target = samples
            .saturating_mul(numerator)
            .saturating_add(denominator - 1)
            / denominator;
        let mut cumulative = 0_u64;
        for (index, bucket) in self.callback_jitter_buckets.iter().enumerate() {
            cumulative = cumulative.saturating_add(bucket.load(Ordering::Relaxed));
            if cumulative >= target {
                return Some(Duration::from_nanos(bucket_upper_nanos(index)));
            }
        }
        Some(Duration::from_nanos(u64::MAX))
    }
}

fn frames_to_nanos(frames: usize, sample_rate: u32) -> u64 {
    ((frames as u128) * 1_000_000_000)
        .div_ceil(u128::from(sample_rate))
        .min(u128::from(u64::MAX)) as u64
}

fn nonzero_duration(nanos: u64) -> Option<Duration> {
    (nanos > 0).then(|| Duration::from_nanos(nanos))
}

fn percentile_buckets(
    buckets: &[AtomicU64; 64],
    samples: u64,
    numerator: u64,
    denominator: u64,
) -> Option<Duration> {
    if samples == 0 {
        return None;
    }
    let target = samples
        .saturating_mul(numerator)
        .saturating_add(denominator - 1)
        / denominator;
    let mut cumulative = 0_u64;
    for (index, bucket) in buckets.iter().enumerate() {
        cumulative = cumulative.saturating_add(bucket.load(Ordering::Relaxed));
        if cumulative >= target {
            return Some(Duration::from_nanos(bucket_upper_nanos(index)));
        }
    }
    Some(Duration::from_nanos(u64::MAX))
}

fn latency_bucket(nanos: u64) -> usize {
    if nanos == 0 {
        0
    } else {
        (63 - nanos.leading_zeros() as usize).min(63)
    }
}

fn bucket_upper_nanos(index: usize) -> u64 {
    if index >= 63 {
        u64::MAX
    } else {
        (1_u64 << (index + 1)).saturating_sub(1)
    }
}

fn update_max(target: &AtomicU64, value: u64) {
    let mut current = target.load(Ordering::Relaxed);
    while value > current {
        match target.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => current = next,
        }
    }
}

fn saturating_add(target: &AtomicU64, value: u64) {
    if value == 0 {
        return;
    }
    let mut current = target.load(Ordering::Relaxed);
    loop {
        let next = current.saturating_add(value);
        match target.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}

#[cfg(windows)]
fn query_qpc_ticks() -> Option<i64> {
    let mut value = 0_i64;
    let ok =
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut value) };
    (ok != 0).then_some(value)
}

#[cfg(windows)]
fn query_qpc_origin() -> Option<QpcOrigin> {
    let mut ticks = 0_i64;
    let mut frequency = 0_i64;
    let counter_ok =
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut ticks) };
    let frequency_ok = unsafe {
        windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency)
    };
    (counter_ok != 0 && frequency_ok != 0 && frequency > 0)
        .then_some(QpcOrigin { ticks, frequency })
}
