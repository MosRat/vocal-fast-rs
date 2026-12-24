//! Real-time, allocation-free host callback port.
//!
//! Used by single-clock hosts (such as an OBS audio filter or DAW plugin) that
//! push captured frames and drain processed frames from the same audio thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use vocal_audio::{
    AudioClock, AudioDirection, AudioError, AudioLatencySnapshot, AudioLatencyStats,
    BlockAssembler, BlockDrainer, DeviceIo, StreamConfig, StreamQueueConfig,
};
use vocal_types::AudioFormat;

use crate::SessionControls;

/// Default maximum frames processed per internal scratch chunk in
/// [`HostPort::process_planar`]. Callbacks larger than this are chunked in a
/// loop with zero heap allocations.
const DEFAULT_MAX_CHUNK_FRAMES: usize = 4096;

/// Summary of one host audio callback invocation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostProcessReport {
    pub frames_processed: usize,
    pub blocks_pushed: usize,
    pub blocks_consumed: usize,
    pub underflow_samples: usize,
    pub input_overflows: usize,
    /// True when audio was passed through untouched (bypass enabled or worker
    /// exited/failed).
    pub passthrough: bool,
    /// True when the output ring is still filling its initial prefill target
    /// (silence was emitted without counting as an underflow).
    pub priming: bool,
}

/// Real-time callback endpoint paired with a [`crate::ProcessingSession`].
///
/// All steady-state processing methods ([`Self::process_interleaved`] and
/// [`Self::process_planar`]) are lock-free, non-blocking, and allocate zero
/// heap memory.
pub struct HostPort {
    device: DeviceIo,
    startup_frames: usize,
    remaining_startup: usize,
    assembler: BlockAssembler,
    drainer: BlockDrainer,
    stream: StreamConfig,
    queues: StreamQueueConfig,
    scratch: Vec<f32>,
    max_chunk_frames: usize,
    clock: AudioClock,
    latency: Arc<AudioLatencyStats>,
    worker_alive: Arc<AtomicBool>,
    controls: SessionControls,
    last_callback: Option<vocal_audio::AudioTimestamp>,
    was_passthrough: bool,
    conversion_delay_micros: u64,
    processing_batch_frames: usize,
}

impl HostPort {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: DeviceIo,
        startup_frames: usize,
        stream: StreamConfig,
        queues: StreamQueueConfig,
        latency: Arc<AudioLatencyStats>,
        worker_alive: Arc<AtomicBool>,
        controls: SessionControls,
        conversion_delay_micros: u64,
        processing_batch_frames: usize,
    ) -> Result<Self, AudioError> {
        let assembler = BlockAssembler::new(stream)?;
        // Conceal transient host-callback underflows with a 3 ms allocation-free
        // per-channel fade-out/fade-in to avoid audible hard-zero clicks.
        let drainer = BlockDrainer::new(stream)?.with_underflow_fade_ms(3.0);
        let max_chunk_frames = stream.block_frames.max(DEFAULT_MAX_CHUNK_FRAMES);
        let scratch_samples = max_chunk_frames
            .checked_mul(usize::from(stream.format.channels))
            .ok_or_else(|| {
                AudioError::InvalidConfig("host scratch buffer overflows usize".into())
            })?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(scratch_samples)
            .map_err(|error| AudioError::AllocationFailed(error.to_string()))?;
        scratch.resize(scratch_samples, 0.0);

        Ok(Self {
            device,
            startup_frames,
            remaining_startup: startup_frames,
            assembler,
            drainer,
            stream,
            queues,
            scratch,
            max_chunk_frames,
            clock: AudioClock::new(),
            latency,
            worker_alive,
            controls,
            last_callback: None,
            was_passthrough: false,
            conversion_delay_micros,
            processing_batch_frames,
        })
    }

    pub fn format(&self) -> AudioFormat {
        self.stream.format
    }

    pub fn stream_config(&self) -> StreamConfig {
        self.stream
    }

    pub fn queue_config(&self) -> StreamQueueConfig {
        self.queues
    }

    pub fn controls(&self) -> &SessionControls {
        &self.controls
    }

    pub fn latency_stats(&self) -> Arc<AudioLatencyStats> {
        Arc::clone(&self.latency)
    }

    pub fn latency_snapshot(&self) -> AudioLatencySnapshot {
        self.latency.snapshot()
    }

    pub fn is_worker_alive(&self) -> bool {
        self.worker_alive.load(Ordering::Acquire)
    }

    /// Nominal pipeline latency in host frames (render prefill + format
    /// converter causal group delay).
    pub fn nominal_latency_frames(&self) -> usize {
        let prefill_frames = self
            .queues
            .render_prefill_blocks
            .saturating_mul(self.stream.block_frames)
            .max(self.startup_frames);
        let conv_frames = ((self.conversion_delay_micros as u128
            * u128::from(self.stream.format.sample_rate))
            / 1_000_000) as usize;
        prefill_frames.saturating_add(conv_frames)
    }

    /// Nominal pipeline latency in milliseconds. Useful for host A/V sync
    /// guidance (e.g. OBS webcam render delay or audio sync offset).
    pub fn nominal_latency_ms(&self) -> f64 {
        self.nominal_latency_frames() as f64 * 1000.0
            / f64::from(self.stream.format.sample_rate.max(1))
    }

    pub fn processing_batch_frames(&self) -> usize {
        self.processing_batch_frames
    }

    /// Reset partial assembler/drainer buffers, discard stale queued render
    /// blocks, and signal a discontinuity to the worker so stale history is
    /// flushed before the next batch.
    pub fn mark_discontinuity(&mut self) {
        self.remaining_startup = self.startup_frames;
        self.assembler.reset();
        self.drainer.reset();
        self.device.input.mark_discontinuity();
        // Re-arm and discard pre-gap render slots even below prefill.
        self.device.output.ready_for_playback();
        self.latency.record_discontinuity();
    }

    /// Process interleaved `f32` audio in place.
    ///
    /// Lock-free, non-blocking, zero heap allocations. When bypassed or when
    /// the background worker has failed/exited, `samples` is left untouched.
    pub fn process_interleaved(
        &mut self,
        samples: &mut [f32],
    ) -> Result<HostProcessReport, AudioError> {
        let channels = usize::from(self.stream.format.channels);
        if !samples.len().is_multiple_of(channels) {
            return Err(AudioError::PartialFrame);
        }
        let frames = samples.len() / channels;
        if frames == 0 {
            return Ok(HostProcessReport::default());
        }
        if !self.worker_alive.load(Ordering::Acquire) || self.controls.is_bypassed() {
            self.was_passthrough = true;
            return Ok(HostProcessReport {
                frames_processed: frames,
                passthrough: true,
                ..HostProcessReport::default()
            });
        }
        if self.was_passthrough {
            self.was_passthrough = false;
            self.mark_discontinuity();
        }
        let timestamp = self.record_callback_tick(frames);
        let mut report = HostProcessReport {
            frames_processed: frames,
            ..HostProcessReport::default()
        };
        self.push_and_drain_chunk(samples, timestamp, &mut report)?;
        self.record_queue_stats();
        Ok(report)
    }

    /// Process planar `f32` audio in place (e.g., OBS `obs_audio_data.data`).
    ///
    /// Lock-free, non-blocking, zero heap allocations — arbitrarily large
    /// `frames` are chunked through a pre-allocated interleaved scratch buffer.
    /// When bypassed or when the background worker has failed/exited, `planes`
    /// are left untouched.
    pub fn process_planar(
        &mut self,
        planes: &mut [&mut [f32]],
        frames: usize,
    ) -> Result<HostProcessReport, AudioError> {
        let channels = usize::from(self.stream.format.channels);
        if planes.len() < channels {
            return Err(AudioError::InvalidConfig(
                "planar buffer has fewer channels than configured stream".into(),
            ));
        }
        for plane in planes.iter().take(channels) {
            if plane.len() < frames {
                return Err(AudioError::InvalidConfig(
                    "planar channel buffer is shorter than requested frame count".into(),
                ));
            }
        }
        if frames == 0 {
            return Ok(HostProcessReport::default());
        }
        if !self.worker_alive.load(Ordering::Acquire) || self.controls.is_bypassed() {
            self.was_passthrough = true;
            return Ok(HostProcessReport {
                frames_processed: frames,
                passthrough: true,
                ..HostProcessReport::default()
            });
        }
        if self.was_passthrough {
            self.was_passthrough = false;
            self.mark_discontinuity();
        }
        let base_ts = self.record_callback_tick(frames);
        let mut report = HostProcessReport {
            frames_processed: frames,
            ..HostProcessReport::default()
        };
        if channels == 1 {
            self.push_and_drain_chunk(&mut planes[0][..frames], base_ts, &mut report)?;
            self.record_queue_stats();
            return Ok(report);
        }
        let total_samples = self
            .assembler
            .buffered_samples()
            .saturating_add(frames.saturating_mul(channels));
        if total_samples > 0 {
            let total_blocks = total_samples.div_ceil(self.stream.block_samples()) as u64;
            self.device.input.claim_sequence_horizon(total_blocks);
        }
        let mut offset = 0;
        while offset < frames {
            let chunk_frames = (frames - offset).min(self.max_chunk_frames);
            let chunk_samples = chunk_frames * channels;
            let chunk_ts = base_ts.later_by(Duration::from_secs_f64(
                offset as f64 / f64::from(self.stream.format.sample_rate),
            ));
            // Interleave into pre-allocated scratch.
            {
                let scratch = &mut self.scratch[..chunk_samples];
                if channels == 2 {
                    let (first, rest) = planes.split_at_mut(1);
                    let left = &first[0][offset..offset + chunk_frames];
                    let right = &rest[0][offset..offset + chunk_frames];
                    for ((pair, &l), &r) in scratch
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(left)
                        .zip(right)
                    {
                        pair[0] = l;
                        pair[1] = r;
                    }
                } else {
                    for frame in 0..chunk_frames {
                        let base = frame * channels;
                        for (ch, plane) in planes.iter().take(channels).enumerate() {
                            scratch[base + ch] = plane[offset + frame];
                        }
                    }
                }
            }
            // Push input and drain processed output into scratch without holding
            // a mutable borrow across `self`.
            let push_result = self.assembler.push_at(
                &self.scratch[..chunk_samples],
                &mut self.device.input,
                chunk_ts,
            );
            match push_result {
                Ok(blocks) => report.blocks_pushed += blocks,
                Err(AudioError::QueueFull) => report.input_overflows += 1,
                Err(error) => return Err(error),
            }
            let skip = self.prime(chunk_frames, &mut report);
            self.scratch[..skip].fill(0.);
            let drain = self.drainer.drain(
                &mut self.scratch[skip..chunk_samples],
                &mut self.device.output,
            )?;
            report.blocks_consumed += drain.blocks_consumed;
            report.underflow_samples += drain.underflow_samples;
            if drain.underflow_samples > 0 {
                self.latency.record_underflow(drain.underflow_samples);
            }
            if drain.source_timestamp.is_set()
                && let Some(age) = self.clock.elapsed_at(drain.source_timestamp, base_ts)
            {
                self.latency.record(age);
            }
            // De-interleave processed samples back into host planes.
            {
                let scratch = &self.scratch[..chunk_samples];
                if channels == 2 {
                    let (first, rest) = planes.split_at_mut(1);
                    let left = &mut first[0][offset..offset + chunk_frames];
                    let right = &mut rest[0][offset..offset + chunk_frames];
                    for ((pair, l), r) in scratch.as_chunks::<2>().0.iter().zip(left).zip(right) {
                        *l = pair[0];
                        *r = pair[1];
                    }
                } else {
                    for frame in 0..chunk_frames {
                        let base = frame * channels;
                        for (ch, plane) in planes.iter_mut().take(channels).enumerate() {
                            plane[offset + frame] = scratch[base + ch];
                        }
                    }
                }
            }
            offset += chunk_frames;
        }
        self.record_queue_stats();
        Ok(report)
    }

    // Account in host frames so variable callback sizes and planar scratch
    // chunks can straddle the exact first playback sample.
    fn prime(&mut self, frames: usize, report: &mut HostProcessReport) -> usize {
        let silent = self.remaining_startup.min(frames);
        self.remaining_startup -= silent;
        report.priming |= silent > 0 || !self.device.output.ready_for_playback();
        silent * usize::from(self.stream.format.channels)
    }

    fn push_and_drain_chunk(
        &mut self,
        samples: &mut [f32],
        timestamp: vocal_audio::AudioTimestamp,
        report: &mut HostProcessReport,
    ) -> Result<(), AudioError> {
        match self
            .assembler
            .push_at(samples, &mut self.device.input, timestamp)
        {
            Ok(blocks) => report.blocks_pushed += blocks,
            Err(AudioError::QueueFull) => report.input_overflows += 1,
            Err(error) => return Err(error),
        }
        let skip = self.prime(
            samples.len() / usize::from(self.stream.format.channels),
            report,
        );
        samples[..skip].fill(0.);
        let drain = self
            .drainer
            .drain(&mut samples[skip..], &mut self.device.output)?;
        report.blocks_consumed += drain.blocks_consumed;
        report.underflow_samples += drain.underflow_samples;
        if drain.underflow_samples > 0 {
            self.latency.record_underflow(drain.underflow_samples);
        }
        if drain.source_timestamp.is_set()
            && let Some(age) = self.clock.elapsed_at(drain.source_timestamp, timestamp)
        {
            self.latency.record(age);
        }
        Ok(())
    }

    fn record_callback_tick(&mut self, frames: usize) -> vocal_audio::AudioTimestamp {
        let now = self.clock.now();
        let expected = Duration::from_secs_f64(
            frames as f64 / f64::from(self.stream.format.sample_rate.max(1)),
        );
        if let Some(previous) = self.last_callback.replace(now)
            && let Some(elapsed) = self.clock.elapsed_at(previous, now)
        {
            self.latency.record_duplex_period(elapsed, expected);
        }
        now
    }

    fn record_queue_stats(&self) {
        let input = self.device.input.stats();
        self.latency.record_queue_state_for(
            AudioDirection::Capture,
            input.queued_blocks,
            input.high_water_blocks,
            input.dropped_full,
            input.dropped_stale,
        );
        let output = self.device.output.stats();
        self.latency.record_queue_state_for(
            AudioDirection::Render,
            output.queued_blocks,
            output.high_water_blocks,
            output.dropped_full,
            output.dropped_stale,
        );
    }
}
