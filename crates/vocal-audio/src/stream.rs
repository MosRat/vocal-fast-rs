use super::config::{
    AudioIoConfig, StreamConfig, StreamQueueConfig, WorkerInputPolicy, WorkerSchedule,
    allocate_samples,
};
use super::error::AudioError;
use super::ring::{
    AudioConsumer, AudioIoStats, AudioProducer, AudioReadLease, AudioRing, AudioWriteLease,
    RingWakeHandle,
};
use super::timing::AudioTimestamp;
use std::time::{Duration, Instant};

/// The callback side and the worker side of a duplex stream.
pub struct StreamIo {
    config: StreamConfig,
    input: AudioRing,
    output: AudioRing,
}

impl StreamIo {
    pub fn new(config: StreamConfig) -> Result<Self, AudioError> {
        Self::new_with_queue_config(config, StreamQueueConfig::symmetric(config.queue_blocks))
    }

    pub fn new_with_io_config(config: AudioIoConfig) -> Result<Self, AudioError> {
        let config = config.validate()?;
        Self::new_duplex(config.stream, config.stream, config.queues)
    }

    /// Independent endpoint formats and block sizes. Blocks represent approximately
    /// the same duration, but the worker may publish zero, one or multiple render
    /// blocks after resampling. There is no one-to-one sample-count assumption.
    pub fn new_duplex(
        capture: StreamConfig,
        render: StreamConfig,
        queues: StreamQueueConfig,
    ) -> Result<Self, AudioError> {
        let queues = queues.validate()?;
        Ok(Self {
            config: capture.validate()?,
            input: AudioRing::new(capture.with_queue_blocks(queues.input_blocks))?,
            output: AudioRing::new_with_prefill(
                render.with_queue_blocks(queues.output_blocks),
                queues.render_prefill_blocks,
            )?,
        })
    }

    /// Construct a duplex stream with separate capture and render ring
    /// capacities. `StreamConfig::queue_blocks` remains the symmetric default
    /// used by [`Self::new`].
    pub fn new_with_queue_config(
        config: StreamConfig,
        queues: StreamQueueConfig,
    ) -> Result<Self, AudioError> {
        Self::new_with_io_config(AudioIoConfig::new(config, queues))
    }

    pub fn config(&self) -> StreamConfig {
        self.config
    }

    pub fn output_config(&self) -> StreamConfig {
        self.output.config()
    }

    pub fn queue_config(&self) -> StreamQueueConfig {
        StreamQueueConfig::new(
            self.input.config().queue_blocks,
            self.output.config().queue_blocks,
        )
        .with_render_prefill(self.output.prefill_blocks())
    }

    pub fn split(self) -> (DeviceIo, WorkerIo) {
        let (input_producer, input_consumer) = self.input.split();
        let (output_producer, output_consumer) =
            self.output.split_with_capture(Some(&input_consumer));
        (
            DeviceIo {
                input: input_producer,
                output: output_consumer,
            },
            WorkerIo {
                input: input_consumer,
                output: output_producer,
            },
        )
    }
}

pub struct DeviceIo {
    pub input: AudioProducer,
    pub output: AudioConsumer,
}

impl DeviceIo {
    pub fn stats(&self) -> AudioIoStats {
        AudioIoStats {
            input: self.input.stats(),
            output: self.output.stats(),
        }
    }
}

pub struct WorkerIo {
    pub input: AudioConsumer,
    pub output: AudioProducer,
}

/// Handle that wakes a worker blocked on either its input or output ring.
#[derive(Clone)]
pub struct WorkerWakeHandle {
    input: RingWakeHandle,
    output: RingWakeHandle,
}

impl WorkerWakeHandle {
    pub fn notify_all(&self) {
        self.input.notify();
        self.output.notify();
    }
}

impl WorkerIo {
    pub fn wake_handle(&self) -> WorkerWakeHandle {
        WorkerWakeHandle {
            input: self.input.wake_handle(),
            output: self.output.wake_handle(),
        }
    }

    pub fn stats(&self) -> AudioIoStats {
        AudioIoStats {
            input: self.input.stats(),
            output: self.output.stats(),
        }
    }
}

impl WorkerIo {
    /// Register the current worker thread with Windows MMCSS. The call must
    /// happen on the thread that owns the inference loop; the returned guard
    /// should stay alive until that loop exits.
    #[cfg(all(feature = "wasapi-backend", target_os = "windows"))]
    pub fn register_mmcss(&self, task: &str) -> Option<crate::threading::MmcssGuard> {
        crate::threading::MmcssGuard::register(task)
    }

    /// Borrow the next input block without copying it out of the queue.
    pub fn try_input(&mut self) -> Result<AudioReadLease<'_>, AudioError> {
        self.input.try_acquire()
    }

    /// Block until an input block is available, then borrow it in place.
    ///
    /// The producer side only publishes an atomic generation and wakes the
    /// waiter; no callback thread takes a mutex or waits for the worker.
    pub fn wait_input(
        &mut self,
        timeout: Option<Duration>,
    ) -> Result<AudioReadLease<'_>, AudioError> {
        if !self.input.wait_for_data(timeout) {
            return Err(timeout.map_or(AudioError::QueueEmpty, |_| AudioError::Timeout));
        }
        self.input.try_acquire()
    }

    /// Wait for input and discard already queued blocks before acquiring the
    /// newest one. This bounds age when the model worker falls behind for a
    /// short interval and makes the drop direction visible in ring stats.
    pub fn wait_latest_input(
        &mut self,
        timeout: Option<Duration>,
    ) -> Result<AudioReadLease<'_>, AudioError> {
        if !self.input.wait_for_data(timeout) {
            return Err(timeout.map_or(AudioError::QueueEmpty, |_| AudioError::Timeout));
        }
        self.input.discard_stale();
        self.input.try_acquire()
    }

    pub fn discard_stale_input(&mut self) -> usize {
        self.input.discard_stale()
    }

    /// Reserve the next output block for the inference backend to fill.
    pub fn try_output(&mut self) -> Result<AudioWriteLease<'_>, AudioError> {
        self.output.try_acquire()
    }

    /// Wait for output space before reserving a slot. This avoids a worker
    /// busy loop when render is temporarily consuming the previous block.
    pub fn wait_output(
        &mut self,
        timeout: Option<Duration>,
    ) -> Result<AudioWriteLease<'_>, AudioError> {
        if !self.output.wait_for_capacity(timeout) {
            return Err(timeout.map_or(AudioError::QueueFull, |_| AudioError::Timeout));
        }
        self.output.try_acquire()
    }

    /// Acquire one input and one output slot together. The pair keeps the two
    /// SPSC queues borrowed independently, allowing an inference step to read
    /// its input while writing its output without an intermediate buffer.
    pub fn try_input_output(
        &mut self,
    ) -> Result<(AudioReadLease<'_>, AudioWriteLease<'_>), AudioError> {
        let Self { input, output } = self;
        let mut output = output.try_acquire()?;
        let input = input.try_acquire()?;
        output.epoch = input.epoch;
        Ok((input, output))
    }

    /// Wait for one input block and one output slot, run the model callback,
    /// and publish the output with the input timestamp. This gives callers a
    /// single standard scheduler primitive instead of accidentally composing
    /// non-blocking `try_input`/`try_output` calls into a busy loop.
    pub fn process_once(
        &mut self,
        schedule: WorkerSchedule,
        process: impl FnOnce(&[f32], &mut [f32]) -> Result<(), AudioError>,
    ) -> Result<(), AudioError> {
        let deadline = schedule.timeout.map(|timeout| Instant::now() + timeout);
        let remaining =
            || deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
        if !self.output.wait_for_capacity(remaining()) {
            return Err(if schedule.timeout.is_some() {
                AudioError::Timeout
            } else {
                AudioError::QueueFull
            });
        }
        // Match `try_input_output`: reserve output capacity first so a full
        // render queue never consumes an input block that cannot be emitted.
        if !self.input.wait_for_data(remaining()) {
            return Err(if schedule.timeout.is_some() {
                AudioError::Timeout
            } else {
                AudioError::QueueEmpty
            });
        }
        if schedule.input_policy == WorkerInputPolicy::Latest {
            self.input.discard_stale();
        }
        let (input, mut output) = self.try_input_output()?;
        let timestamp = input.timestamp();
        process(input.samples(), output.samples_mut())?;
        output.set_timestamp(timestamp);
        output.commit();
        Ok(())
    }
}

/// Assemble arbitrary device callback sizes into fixed inference blocks. The
/// staging buffer is allocated once and is reused for the lifetime of a
/// stream.
pub struct BlockAssembler {
    config: StreamConfig,
    staging: Vec<f32>,
    filled: usize,
    dropped_blocks: u64,
    staging_timestamp: AudioTimestamp,
}

impl BlockAssembler {
    pub fn new(config: StreamConfig) -> Result<Self, AudioError> {
        let config = config.validate()?;
        Ok(Self {
            config,
            staging: allocate_samples(config.block_samples())?,
            filled: 0,
            dropped_blocks: 0,
            staging_timestamp: AudioTimestamp::ZERO,
        })
    }

    pub fn push(
        &mut self,
        input: &[f32],
        producer: &mut AudioProducer,
    ) -> Result<usize, AudioError> {
        self.push_at(input, producer, AudioTimestamp::ZERO)
    }

    pub fn push_at(
        &mut self,
        input: &[f32],
        producer: &mut AudioProducer,
        timestamp: AudioTimestamp,
    ) -> Result<usize, AudioError> {
        self.push_at_with_hook(input, producer, timestamp, |_| {})
    }

    pub(crate) fn push_at_with_hook(
        &mut self,
        input: &[f32],
        producer: &mut AudioProducer,
        timestamp: AudioTimestamp,
        mut on_block: impl FnMut(usize),
    ) -> Result<usize, AudioError> {
        if !input
            .len()
            .is_multiple_of(self.config.format.channels as usize)
        {
            return Err(AudioError::PartialFrame);
        }
        let total_samples = self.filled.saturating_add(input.len());
        if total_samples > 0 {
            let total_blocks = total_samples.div_ceil(self.staging.len()) as u64;
            producer.claim_sequence_horizon(total_blocks);
        }
        let mut offset = 0;
        let mut pushed = 0;
        let mut overflow = false;
        while offset < input.len() {
            let block_timestamp = timestamp.later_by(Duration::from_secs_f64(
                (offset / usize::from(self.config.format.channels)) as f64
                    / f64::from(self.config.format.sample_rate),
            ));
            if self.filled == 0 && input.len() - offset >= self.staging.len() {
                let end = offset + self.staging.len();
                match producer.try_push_at(&input[offset..end], block_timestamp) {
                    Ok(_) => {
                        pushed += 1;
                        on_block(pushed);
                    }
                    Err(AudioError::QueueFull) => {
                        self.dropped_blocks = self.dropped_blocks.saturating_add(1);
                        overflow = true;
                    }
                    Err(error) => return Err(error),
                }
                offset = end;
                continue;
            }
            if self.filled == 0 {
                self.staging_timestamp = block_timestamp;
            }
            let take = (self.staging.len() - self.filled).min(input.len() - offset);
            self.staging[self.filled..self.filled + take]
                .copy_from_slice(&input[offset..offset + take]);
            self.filled += take;
            offset += take;
            if self.filled == self.staging.len() {
                match producer.try_push_at(&self.staging, self.staging_timestamp) {
                    Ok(_) => {
                        pushed += 1;
                        on_block(pushed);
                    }
                    Err(AudioError::QueueFull) => {
                        self.dropped_blocks = self.dropped_blocks.saturating_add(1);
                        overflow = true;
                    }
                    Err(error) => return Err(error),
                }
                self.filled = 0;
                self.staging_timestamp = AudioTimestamp::ZERO;
            }
        }
        if overflow {
            Err(AudioError::QueueFull)
        } else {
            Ok(pushed)
        }
    }

    pub fn buffered_samples(&self) -> usize {
        self.filled
    }

    pub fn dropped_blocks(&self) -> u64 {
        self.dropped_blocks
    }

    pub fn reset(&mut self) {
        self.filled = 0;
        self.staging_timestamp = AudioTimestamp::ZERO;
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DrainReport {
    pub blocks_consumed: usize,
    pub underflow_samples: usize,
    /// Source timestamp of the first rendered frame, or [`AudioTimestamp::ZERO`] when the buffer is silence.
    pub source_timestamp: AudioTimestamp,
}

/// One-frame correction used by an asynchronous device-clock controller.
/// Corrections are intentionally frame sized and placed away from the block
/// boundary to avoid changing the worker's fixed block contract.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FrameSlip {
    #[default]
    None,
    Drop,
    Duplicate,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DrainStats {
    pub blocks_consumed: u64,
    pub underflow_samples: u64,
}

/// Allocation-free per-channel fade-out/fade-in state applied optionally on
/// render underflow and recovery to avoid hard step discontinuities (clicks).
struct UnderflowFade {
    fade_frames: usize,
    channels: usize,
    last_frame: Vec<f32>,
    recovery_from: Vec<f32>,
    in_underflow: bool,
    fade_out_pos: usize,
    fade_in_pos: usize,
}

impl UnderflowFade {
    fn new(channels: usize) -> Result<Self, AudioError> {
        Ok(Self {
            fade_frames: 0,
            channels,
            last_frame: allocate_samples(channels)?,
            recovery_from: allocate_samples(channels)?,
            in_underflow: false,
            fade_out_pos: 0,
            fade_in_pos: 0,
        })
    }

    fn set_fade_frames(&mut self, frames: usize) {
        self.fade_frames = frames.min(usize::MAX - 1);
        self.reset();
    }

    fn reset(&mut self) {
        self.last_frame.fill(0.0);
        self.recovery_from.fill(0.0);
        self.in_underflow = false;
        self.fade_out_pos = self.fade_frames;
        self.fade_in_pos = self.fade_frames;
    }

    fn apply(&mut self, output: &mut [f32], underflow_samples: usize) {
        if self.fade_frames == 0 || output.is_empty() || self.channels == 0 {
            return;
        }
        let valid_samples = output.len().saturating_sub(underflow_samples);
        let denom = (self.fade_frames as f64 + 1.0) as f32;

        if valid_samples > 0 {
            if self.in_underflow {
                self.in_underflow = false;
                self.fade_in_pos = 0;
            }
            if self.fade_in_pos < self.fade_frames {
                let valid_frames = valid_samples / self.channels;
                for frame in 0..valid_frames {
                    if self.fade_in_pos >= self.fade_frames {
                        break;
                    }
                    let gain = (self.fade_in_pos + 1) as f32 / denom;
                    let base = frame * self.channels;
                    for ch in 0..self.channels {
                        output[base + ch] =
                            self.recovery_from[ch] * (1.0 - gain) + output[base + ch] * gain;
                    }
                    self.fade_in_pos += 1;
                }
            }
            let tail_start = valid_samples - self.channels;
            self.last_frame
                .copy_from_slice(&output[tail_start..valid_samples]);
        }

        if underflow_samples > 0 {
            if !self.in_underflow {
                self.in_underflow = true;
                self.fade_out_pos = 0;
                self.recovery_from.copy_from_slice(&self.last_frame);
            }
            let missing_frames = underflow_samples / self.channels;
            for frame in 0..missing_frames {
                if self.fade_out_pos >= self.fade_frames {
                    self.recovery_from.fill(0.0);
                    break;
                }
                let gain = 1.0 - (self.fade_out_pos + 1) as f32 / denom;
                let base = valid_samples + frame * self.channels;
                for ch in 0..self.channels {
                    let sample = self.last_frame[ch] * gain;
                    output[base + ch] = sample;
                    self.recovery_from[ch] = sample;
                }
                self.fade_out_pos += 1;
            }
            if self.fade_out_pos >= self.fade_frames {
                self.last_frame.fill(0.0);
                self.recovery_from.fill(0.0);
            }
        }
    }
}

/// Drain fixed blocks into arbitrary device callback sizes. Underflow is
/// rendered as silence (or optional short fade concealment) and reported to
/// the caller for telemetry.
pub struct BlockDrainer {
    config: StreamConfig,
    current: Vec<f32>,
    offset: usize,
    current_timestamp: AudioTimestamp,
    stats: DrainStats,
    epoch: u64,
    underflow_fade: UnderflowFade,
}

impl BlockDrainer {
    pub fn new(config: StreamConfig) -> Result<Self, AudioError> {
        let config = config.validate()?;
        let channels = usize::from(config.format.channels);
        Ok(Self {
            config,
            current: allocate_samples(config.block_samples())?,
            offset: config.block_samples(),
            current_timestamp: AudioTimestamp::ZERO,
            stats: DrainStats::default(),
            epoch: 0,
            underflow_fade: UnderflowFade::new(channels)?,
        })
    }

    /// Enable allocation-free per-channel fade-out/fade-in concealment on
    /// underflow and recovery. Passing `<= 0.0` keeps exact zero-fill behavior.
    pub fn with_underflow_fade_ms(mut self, fade_ms: f32) -> Self {
        let frames = if fade_ms.is_finite() && fade_ms > 0.0 {
            ((f64::from(self.config.format.sample_rate) * f64::from(fade_ms)) / 1000.0)
                .round()
                .max(1.0) as usize
        } else {
            0
        };
        self.underflow_fade.set_fade_frames(frames);
        self
    }

    /// Enable allocation-free fade concealment using an exact frame count.
    pub fn with_underflow_fade_frames(mut self, fade_frames: usize) -> Self {
        self.underflow_fade.set_fade_frames(fade_frames);
        self
    }

    pub fn drain(
        &mut self,
        output: &mut [f32],
        consumer: &mut AudioConsumer,
    ) -> Result<DrainReport, AudioError> {
        if !output
            .len()
            .is_multiple_of(self.config.format.channels as usize)
        {
            return Err(AudioError::PartialFrame);
        }
        let mut report = DrainReport::default();
        let epoch = consumer.epoch();
        if self.epoch != epoch {
            self.reset();
            self.epoch = epoch;
        }
        if !consumer.ready_for_playback() {
            output.fill(0.0);
            self.underflow_fade.reset();
            return Ok(report);
        }
        // The common WASAPI/cpal path uses a fixed engine period equal to one
        // inference block. Read directly into the device buffer and avoid the
        // extra `current` staging copy in that case.
        if self.offset == self.current.len() && output.len() == self.current.len() {
            match consumer.try_copy_into_with_timestamp(output) {
                Ok((_, timestamp)) => {
                    report.blocks_consumed = 1;
                    report.source_timestamp = timestamp;
                    self.underflow_fade.apply(output, 0);
                    self.record(report);
                    return Ok(report);
                }
                Err(AudioError::QueueEmpty) => {
                    output.fill(0.0);
                    report.underflow_samples = output.len();
                    self.underflow_fade.apply(output, report.underflow_samples);
                    self.record(report);
                    return Ok(report);
                }
                Err(error) => return Err(error),
            }
        }
        let mut written = 0;
        while written < output.len() {
            if self.offset == self.current.len() {
                match consumer.try_copy_into_with_timestamp(&mut self.current) {
                    Ok((_, timestamp)) => {
                        self.offset = 0;
                        self.current_timestamp = timestamp;
                        report.blocks_consumed += 1;
                    }
                    Err(AudioError::QueueEmpty) => {
                        output[written..].fill(0.0);
                        report.underflow_samples += output.len() - written;
                        break;
                    }
                    Err(error) => return Err(error),
                }
            }
            if written == 0 {
                report.source_timestamp = self.current_frame_timestamp();
            }
            let take = (self.current.len() - self.offset).min(output.len() - written);
            output[written..written + take]
                .copy_from_slice(&self.current[self.offset..self.offset + take]);
            self.offset += take;
            written += take;
        }
        self.underflow_fade.apply(output, report.underflow_samples);
        self.record(report);
        Ok(report)
    }

    /// Drain with one optional frame slip. `Drop` consumes one additional
    /// source frame and `Duplicate` consumes one fewer source frame. The
    /// normal path remains the existing zero-copy/direct fast path.
    pub fn drain_with_slip(
        &mut self,
        output: &mut [f32],
        consumer: &mut AudioConsumer,
        slip: FrameSlip,
    ) -> Result<DrainReport, AudioError> {
        if slip == FrameSlip::None {
            return self.drain(output, consumer);
        }
        if !output
            .len()
            .is_multiple_of(self.config.format.channels as usize)
        {
            return Err(AudioError::PartialFrame);
        }
        let epoch = consumer.epoch();
        if self.epoch != epoch {
            self.reset();
            self.epoch = epoch;
        }
        if !consumer.ready_for_playback() {
            output.fill(0.0);
            self.underflow_fade.reset();
            return Ok(DrainReport::default());
        }
        let channels = self.config.format.channels as usize;
        let output_frames = output.len() / channels;
        if output_frames < 2 {
            return self.drain(output, consumer);
        }
        let correction_frame = output_frames / 2;
        let mut report = DrainReport::default();

        for frame in 0..output_frames {
            if self.offset == self.current.len() {
                match consumer.try_copy_into_with_timestamp(&mut self.current) {
                    Ok((_, timestamp)) => {
                        self.offset = 0;
                        self.current_timestamp = timestamp;
                        report.blocks_consumed += 1;
                    }
                    Err(AudioError::QueueEmpty) => {
                        let start = frame * channels;
                        output[start..].fill(0.0);
                        report.underflow_samples += output.len() - start;
                        break;
                    }
                    Err(error) => return Err(error),
                }
            }

            if frame == correction_frame && slip == FrameSlip::Drop {
                self.offset += channels;
                if self.offset == self.current.len() {
                    match consumer.try_copy_into_with_timestamp(&mut self.current) {
                        Ok((_, timestamp)) => {
                            self.offset = 0;
                            self.current_timestamp = timestamp;
                            report.blocks_consumed += 1;
                        }
                        Err(AudioError::QueueEmpty) => {
                            // The dropped source frame has no replacement.
                            // Clear it as well as the remaining tail: the
                            // caller normally reuses a pre-allocated output
                            // buffer, so leaving this range untouched would
                            // replay samples from the previous callback.
                            let start = frame * channels;
                            output[start..].fill(0.0);
                            report.underflow_samples += output.len() - start;
                            break;
                        }
                        Err(error) => return Err(error),
                    }
                }
            }

            if frame == 0 {
                report.source_timestamp = self.current_frame_timestamp();
            }
            let start = frame * channels;
            output[start..start + channels]
                .copy_from_slice(&self.current[self.offset..self.offset + channels]);
            if !(frame == correction_frame && slip == FrameSlip::Duplicate) {
                self.offset += channels;
            }
        }
        self.underflow_fade.apply(output, report.underflow_samples);
        self.record(report);
        Ok(report)
    }

    fn current_frame_timestamp(&self) -> AudioTimestamp {
        let frame = self.offset / usize::from(self.config.format.channels);
        self.current_timestamp.later_by(Duration::from_secs_f64(
            frame as f64 / f64::from(self.config.format.sample_rate),
        ))
    }

    fn record(&mut self, report: DrainReport) {
        self.stats.blocks_consumed = self
            .stats
            .blocks_consumed
            .saturating_add(report.blocks_consumed as u64);
        self.stats.underflow_samples = self
            .stats
            .underflow_samples
            .saturating_add(report.underflow_samples as u64);
    }

    pub fn stats(&self) -> DrainStats {
        self.stats
    }

    /// Samples already staged locally and waiting to be copied to the next
    /// device callback. This is separate from output ring depth in latency
    /// profiles because it can hide an additional partial block.
    pub fn pending_samples(&self) -> usize {
        self.current.len().saturating_sub(self.offset)
    }

    /// Whether the next device block can be read directly from the ring.
    /// This is the zero-copy fast path used by the native WASAPI adapter when
    /// its engine period equals the model block size.
    pub fn can_drain_direct(&self, output_samples: usize) -> bool {
        self.offset == self.current.len() && output_samples == self.current.len()
    }

    #[cfg(all(feature = "wasapi-backend", target_os = "windows"))]
    pub(crate) fn record_direct_block(&mut self) {
        self.stats.blocks_consumed = self.stats.blocks_consumed.saturating_add(1);
    }

    pub fn reset(&mut self) {
        self.offset = self.current.len();
        self.current_timestamp = AudioTimestamp::ZERO;
        self.underflow_fade.reset();
    }
}

/// Device adapters can use these aliases to make the callback contract
/// explicit: callbacks operate on interleaved f32 samples.
pub type F32InputCallback<'a> = dyn FnMut(&[f32]) + Send + 'a;
pub type F32OutputCallback<'a> = dyn FnMut(&mut [f32]) + Send + 'a;

#[test]
fn extreme_public_fades_remain_finite() {
    let cfg = StreamConfig {
        format: vocal_types::AudioFormat::MONO_48K,
        block_frames: 480,
        queue_blocks: 3,
    };
    for mut drainer in [
        BlockDrainer::new(cfg)
            .unwrap()
            .with_underflow_fade_frames(usize::MAX),
        BlockDrainer::new(cfg)
            .unwrap()
            .with_underflow_fade_ms(f32::MAX),
    ] {
        let mut output = [1.; 8];
        drainer.underflow_fade.apply(&mut output, 0);
        drainer.underflow_fade.apply(&mut output, 8);
        assert!(output.iter().all(|x| x.is_finite()));
    }
}
