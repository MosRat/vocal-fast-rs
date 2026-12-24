//! Worker-owned, bounded PCM conversion. Endpoint callbacks only exchange
//! native-format blocks through SPSC rings; filter state never crosses threads.

use super::{
    AudioError, AudioTimestamp, StreamConfig, WorkerInputPolicy, WorkerIo, WorkerSchedule,
    allocate_samples,
};
use std::f64::consts::PI;
use vocal_types::AudioFormat;

const TAPS: usize = 64;
const PHASES: usize = 1024;

/// Stateful polyphase Blackman-windowed sinc resampler for interleaved f32.
/// A causal FIR delay avoids depending on future callbacks. Filter length
/// scales with decimation so high source rates retain an anti-aliasing stopband. The
/// fractional cursor and filter history survive arbitrary block boundaries.
/// Equal-rate conversion bypasses the filter and has no added delay.
/// Equal channel counts preserve channel order. Other layouts use a normalized
/// mono mix replicated into each destination channel (voice routing, not spatial
/// surround remixing; no speaker positions are inferred from a channel count).
pub struct StreamingFormatConverter {
    input: AudioFormat,
    output: AudioFormat,
    max_input_frames: usize,
    history_channels: usize,
    history: Vec<f32>,
    kernel: Vec<f32>,
    taps: usize,
    phases: usize,
    exact_phases: bool,
    step_whole: usize,
    step_frac: u64,
    step_den: u64,
    frame_cursor: usize,
    frac_rem: u64,
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a.max(1)
}

struct PolyphaseSincTable {
    kernel: Vec<f32>,
    taps: usize,
    phases: usize,
    exact_phases: bool,
    step_num: u64,
    step_whole: usize,
    step_frac: u64,
    step_den: u64,
}

fn validate_sample_rate(rate: u32) -> Result<(), AudioError> {
    if !(8_000..=384_000).contains(&rate) {
        return Err(AudioError::InvalidConfig(
            "resampling supports 8–384 kHz sample rates".into(),
        ));
    }
    Ok(())
}

fn build_polyphase_sinc_table(
    input_rate: u32,
    output_rate: u32,
) -> Result<PolyphaseSincTable, AudioError> {
    let taps = TAPS * input_rate.div_ceil(output_rate).max(1) as usize;
    let g = gcd_u64(u64::from(input_rate), u64::from(output_rate));
    let step_num = u64::from(input_rate) / g;
    let step_den = u64::from(output_rate) / g;
    let step_whole = (step_num / step_den) as usize;
    let step_frac = step_num % step_den;
    let exact_phases = step_den <= PHASES as u64;
    let phases = if exact_phases {
        step_den as usize
    } else {
        PHASES
    };

    let mut kernel = Vec::new();
    if input_rate != output_rate {
        kernel = allocate_samples(phases * taps)?;
        let cutoff = (f64::from(output_rate) / f64::from(input_rate)).min(1.0) * 0.94;
        let half_taps = (taps / 2) as f64;
        let center_offset = (taps / 2 - 1) as f64;
        for phase in 0..phases {
            let fraction = phase as f64 / phases as f64;
            let row = &mut kernel[phase * taps..(phase + 1) * taps];
            let mut sum = 0.0;
            for (tap, value) in row.iter_mut().enumerate() {
                let x = tap as f64 - center_offset - fraction;
                let sinc = if x.abs() < 1e-12 {
                    cutoff
                } else {
                    (PI * cutoff * x).sin() / (PI * x)
                };
                let window = 0.42
                    + 0.5 * (PI * x / half_taps).cos()
                    + 0.08 * (2.0 * PI * x / half_taps).cos();
                *value = (sinc * window) as f32;
                sum += f64::from(*value);
            }
            let inv_sum = (1.0 / sum) as f32;
            for value in row {
                *value *= inv_sum;
            }
        }
    }
    Ok(PolyphaseSincTable {
        kernel,
        taps,
        phases,
        exact_phases,
        step_num,
        step_whole,
        step_frac,
        step_den,
    })
}

fn reflect_index(index: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let mut r = index.rem_euclid(period);
    if r >= len as isize {
        r = period - r;
    }
    r as usize
}

/// Stateless, zero-phase-shift polyphase Blackman-windowed sinc block resampler
/// for overlapping decoder revisions (e.g. RVC 32/40/48 kHz tails resampled to
/// host 44.1/48 kHz before SOLA crossfading).
///
/// Unlike [`StreamingFormatConverter`], this does not carry causal filter state
/// across calls, uses symmetric reflection at block edges, and matches exact
/// rounded output length with zero group-delay offset. Equal-rate conversion
/// bypasses the FIR kernel and copies directly.
pub struct BlockSincResampler {
    input_rate: u32,
    output_rate: u32,
    table: PolyphaseSincTable,
    padded: Vec<f32>,
}

impl BlockSincResampler {
    pub fn new(input_rate: u32, output_rate: u32) -> Result<Self, AudioError> {
        validate_sample_rate(input_rate)?;
        validate_sample_rate(output_rate)?;
        let table = build_polyphase_sinc_table(input_rate, output_rate)?;
        Ok(Self {
            input_rate,
            output_rate,
            table,
            padded: Vec::new(),
        })
    }

    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    pub fn resampled_len(input_len: usize, input_rate: u32, output_rate: u32) -> usize {
        if input_len == 0 || input_rate == 0 {
            return 0;
        }
        if input_rate == output_rate {
            return input_len;
        }
        ((u128::from(input_len as u64) * u128::from(output_rate) + u128::from(input_rate / 2))
            / u128::from(input_rate)) as usize
    }

    /// Resample mono `input` into `output`, reusing internal reflection scratch
    /// and caller storage so steady-state streaming performs zero allocations.
    pub fn process_into(&mut self, input: &[f32], output: &mut Vec<f32>) {
        output.clear();
        if input.is_empty() || self.table.kernel.is_empty() {
            output.extend_from_slice(input);
            return;
        }
        let output_len = Self::resampled_len(input.len(), self.input_rate, self.output_rate);
        if output_len == 0 {
            return;
        }
        let taps = self.table.taps;
        let left_pad = taps / 2 - 1;
        let max_pos_num = (output_len - 1) as u128 * u128::from(self.table.step_num);
        let max_whole = (max_pos_num / u128::from(self.table.step_den)) as usize
            + usize::from(!self.table.exact_phases);
        let min_padded_len = max_whole + taps;
        let right_pad = min_padded_len.saturating_sub(left_pad + input.len());

        self.padded.clear();
        self.padded.reserve(left_pad + input.len() + right_pad);
        for p in 0..left_pad {
            let idx = reflect_index(p as isize - left_pad as isize, input.len());
            self.padded.push(input[idx]);
        }
        self.padded.extend_from_slice(input);
        for q in 0..right_pad {
            let idx = reflect_index(input.len() as isize + q as isize, input.len());
            self.padded.push(input[idx]);
        }

        output.reserve(output_len);
        let padded = self.padded.as_slice();
        let kernel = self.table.kernel.as_slice();
        let mut whole = 0usize;
        let mut frac_rem = 0u64;
        for _ in 0..output_len {
            let (m_eval, phase) = if self.table.exact_phases {
                (whole, frac_rem as usize)
            } else {
                let rounded = (frac_rem * self.table.phases as u64 + self.table.step_den / 2)
                    / self.table.step_den;
                if rounded >= self.table.phases as u64 {
                    (whole + 1, 0)
                } else {
                    (whole, rounded as usize)
                }
            };
            let slice = &padded[m_eval..m_eval + taps];
            let weights = &kernel[phase * taps..(phase + 1) * taps];
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            for (&[x0, x1, x2, x3], &[w0, w1, w2, w3]) in slice
                .as_chunks::<4>()
                .0
                .iter()
                .zip(weights.as_chunks::<4>().0)
            {
                s0 += x0 * w0;
                s1 += x1 * w1;
                s2 += x2 * w2;
                s3 += x3 * w3;
            }
            output.push((s0 + s1) + (s2 + s3));

            whole += self.table.step_whole;
            frac_rem += self.table.step_frac;
            if frac_rem >= self.table.step_den {
                frac_rem -= self.table.step_den;
                whole += 1;
            }
        }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        self.process_into(input, &mut out);
        out
    }
}

impl StreamingFormatConverter {
    pub fn new(
        input: AudioFormat,
        output: AudioFormat,
        max_input_frames: usize,
    ) -> Result<Self, AudioError> {
        for format in [input, output] {
            format
                .validate()
                .map_err(|e| AudioError::InvalidConfig(e.to_string()))?;
            if !(8_000..=384_000).contains(&format.sample_rate) || format.channels > 64 {
                return Err(AudioError::InvalidConfig(
                    "conversion supports 8–384 kHz and 1–64 channels".into(),
                ));
            }
        }
        if max_input_frames == 0 || max_input_frames > 1_048_576 {
            return Err(AudioError::InvalidConfig(
                "invalid converter block capacity".into(),
            ));
        }
        // When channel counts differ, `map_channels` mixes to mono and replicates
        // into every output channel. Keep history single-channel so the FIR runs
        // once per frame on contiguous samples and replicates on output write.
        let history_channels = if input.channels == output.channels {
            usize::from(output.channels)
        } else {
            1
        };
        let table = build_polyphase_sinc_table(input.sample_rate, output.sample_rate)?;
        let mut history = allocate_samples((max_input_frames + table.taps) * history_channels)?;
        history.truncate(table.taps * history_channels);

        Ok(Self {
            input,
            output,
            max_input_frames,
            history_channels,
            history,
            kernel: table.kernel,
            taps: table.taps,
            phases: table.phases,
            exact_phases: table.exact_phases,
            step_whole: table.step_whole,
            step_frac: table.step_frac,
            step_den: table.step_den,
            frame_cursor: table.taps,
            frac_rem: 0,
        })
    }

    pub fn output_capacity_samples(&self) -> usize {
        ((self.max_input_frames as u64 * u64::from(self.output.sample_rate))
            .div_ceil(u64::from(self.input.sample_rate)) as usize
            + 2)
            * usize::from(self.output.channels)
    }

    pub fn delay_frames(&self) -> usize {
        if self.kernel.is_empty() {
            0
        } else {
            self.taps / 2
        }
    }

    /// Number of input frames held in the causal FIR history that contribute
    /// to subsequent output samples.
    pub fn input_history_frames(&self) -> usize {
        if self.kernel.is_empty() {
            0
        } else {
            self.taps.saturating_sub(1)
        }
    }

    pub fn reset(&mut self) {
        self.history.resize(self.taps * self.history_channels, 0.0);
        self.history.fill(0.0);
        self.frame_cursor = self.taps;
        self.frac_rem = 0;
    }

    /// Reuses caller storage. Capacity must be prepared before starting a worker.
    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) -> Result<(), AudioError> {
        output.clear();
        self.process_append(samples, output).map(|_| ())
    }

    /// Appends converted samples directly into preallocated caller storage
    /// without clearing existing contents. Returns the number of appended samples.
    pub fn process_append(
        &mut self,
        samples: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<usize, AudioError> {
        let input_channels = usize::from(self.input.channels);
        let output_channels = usize::from(self.output.channels);
        if !samples.len().is_multiple_of(input_channels) {
            return Err(AudioError::PartialFrame);
        }
        if samples.len() / input_channels > self.max_input_frames {
            return Err(AudioError::InvalidConfig(
                "converter input exceeds its prepared capacity".into(),
            ));
        }
        if output.capacity().saturating_sub(output.len()) < self.output_capacity_samples() {
            return Err(AudioError::InvalidConfig(
                "converter output scratch was not preallocated".into(),
            ));
        }
        let start_len = output.len();
        if self.kernel.is_empty() {
            map_channels(samples, input_channels, output_channels, output);
            return Ok(output.len() - start_len);
        }
        let history_channels = self.history_channels;
        map_channels(samples, input_channels, history_channels, &mut self.history);
        let frames = self.history.len() / history_channels;
        let taps = self.taps;
        let start_back = taps - 1;
        while self.frame_cursor < frames {
            let start = self.frame_cursor - start_back;
            let phase = if self.exact_phases {
                self.frac_rem as usize
            } else {
                ((self.frac_rem * self.phases as u64) / self.step_den) as usize
            };
            let weights = &self.kernel[phase * taps..(phase + 1) * taps];
            match history_channels {
                1 => {
                    let slice = &self.history[start..start + taps];
                    let mut value = 0.0_f32;
                    for (&sample, &weight) in slice.iter().zip(weights) {
                        value += sample * weight;
                    }
                    if output_channels == 1 {
                        output.push(value);
                    } else {
                        output.extend(std::iter::repeat_n(value, output_channels));
                    }
                }
                2 => {
                    let slice = &self.history[start * 2..(start + taps) * 2];
                    let mut left = 0.0_f32;
                    let mut right = 0.0_f32;
                    for (&[p0, p1], &weight) in slice.as_chunks::<2>().0.iter().zip(weights) {
                        left += p0 * weight;
                        right += p1 * weight;
                    }
                    output.push(left);
                    output.push(right);
                }
                _ => {
                    let slice =
                        &self.history[start * history_channels..(start + taps) * history_channels];
                    let base = output.len();
                    output.resize(base + history_channels, 0.0);
                    let out_frame = &mut output[base..base + history_channels];
                    for (frame, &weight) in slice.chunks_exact(history_channels).zip(weights) {
                        for (dst, &src) in out_frame.iter_mut().zip(frame) {
                            *dst += src * weight;
                        }
                    }
                }
            }
            self.frame_cursor += self.step_whole;
            self.frac_rem += self.step_frac;
            if self.frac_rem >= self.step_den {
                self.frac_rem -= self.step_den;
                self.frame_cursor += 1;
            }
        }
        let remove = self
            .frame_cursor
            .saturating_sub(taps)
            .min(frames.saturating_sub(taps));
        if remove > 0 {
            self.history.copy_within(remove * history_channels.., 0);
            self.history.truncate((frames - remove) * history_channels);
            self.frame_cursor -= remove;
        }
        Ok(output.len() - start_len)
    }
}

fn map_channels(
    input: &[f32],
    input_channels: usize,
    output_channels: usize,
    output: &mut Vec<f32>,
) {
    if input_channels == output_channels {
        output.extend_from_slice(input);
    } else if input_channels == 1 {
        for &sample in input {
            output.extend(std::iter::repeat_n(sample, output_channels));
        }
    } else if output_channels == 1 {
        let inv = 1.0 / input_channels as f32;
        if input_channels == 2 {
            for &[l, r] in input.as_chunks::<2>().0 {
                output.push((l + r) * 0.5);
            }
        } else {
            for frame in input.chunks_exact(input_channels) {
                output.push(frame.iter().sum::<f32>() * inv);
            }
        }
    } else {
        let inv = 1.0 / input_channels as f32;
        for frame in input.chunks_exact(input_channels) {
            let mono = frame.iter().sum::<f32>() * inv;
            output.extend(std::iter::repeat_n(mono, output_channels));
        }
    }
}

/// Standard blocking scheduler for differently sized capture/render slots.
/// Mutable converter and assembler state belongs exclusively to the worker.
pub struct DuplexWorkerAdapter {
    capture: StreamConfig,
    render: StreamConfig,
    processing: AudioFormat,
    input_converter: StreamingFormatConverter,
    output_converter: StreamingFormatConverter,
    logical_output_converter: Option<StreamingFormatConverter>,
    logical_output_scratch: Vec<f32>,
    logical_output_format: AudioFormat,
    batch_samples: usize,
    input_batch: Vec<f32>,
    batch_blocks: std::collections::VecDeque<(u64, usize)>,
    converted: Vec<f32>,
    input_timestamp: AudioTimestamp,
    pending_render: Vec<f32>,
    render_offset: usize,
    render_timestamp: AudioTimestamp,
    discontinuity: bool,
    epoch: u64,
    last_sequence: Option<u64>,
    last_observed_sequence: Option<u64>,
    input_boundary_armed: bool,
    stale_until_sequence: u64,
    stale_batch_samples: usize,
}

impl DuplexWorkerAdapter {
    pub fn new(worker: &WorkerIo, processing: AudioFormat) -> Result<Self, AudioError> {
        Self::with_formats(worker, processing, processing)
    }

    /// Logical runtime formats are independent from both physical endpoints.
    pub fn with_formats(
        worker: &WorkerIo,
        processing: AudioFormat,
        logical_output_format: AudioFormat,
    ) -> Result<Self, AudioError> {
        Self::with_batch_frames(worker, processing, logical_output_format, 0)
    }

    /// Accumulate native device periods into complete model batches, then
    /// publish the whole result to render. A full output queue retains its
    /// unwritten tail across timeouts; it never silently discards model output.
    pub fn with_batch_frames(
        worker: &WorkerIo,
        processing: AudioFormat,
        logical_output_format: AudioFormat,
        batch_frames: usize,
    ) -> Result<Self, AudioError> {
        let capture = worker.input.config();
        let render = worker.output.config();
        let input_converter =
            StreamingFormatConverter::new(capture.format, processing, capture.block_frames)?;
        let internal_frames =
            input_converter.output_capacity_samples() / usize::from(processing.channels);
        let process_frames = if batch_frames == 0 {
            internal_frames
        } else {
            batch_frames
        };
        let logical_output_converter = if processing != logical_output_format {
            Some(StreamingFormatConverter::new(
                processing,
                logical_output_format,
                process_frames,
            )?)
        } else {
            None
        };
        let logical_output_scratch = match &logical_output_converter {
            Some(converter) => allocate_samples(converter.output_capacity_samples())?,
            None => Vec::new(),
        };
        let output_frames = logical_output_converter
            .as_ref()
            .map_or(process_frames, |converter| {
                converter.output_capacity_samples() / usize::from(logical_output_format.channels)
            });
        let output_converter =
            StreamingFormatConverter::new(logical_output_format, render.format, output_frames)?;
        let batch_samples = batch_frames
            .checked_mul(usize::from(processing.channels))
            .ok_or_else(|| AudioError::InvalidConfig("batch size overflows usize".into()))?;
        let mut input_batch = allocate_samples(
            batch_samples
                .checked_add(input_converter.output_capacity_samples())
                .ok_or_else(|| {
                    AudioError::InvalidConfig("batch capacity overflows usize".into())
                })?,
        )?;
        input_batch.clear();
        // A converted block contributes at least one sample or is omitted.
        let mut batch_blocks = std::collections::VecDeque::new();
        batch_blocks
            .try_reserve_exact(input_batch.capacity())
            .map_err(|error| AudioError::AllocationFailed(error.to_string()))?;
        let mut pending_render = allocate_samples(
            output_converter
                .output_capacity_samples()
                .checked_add(render.block_samples())
                .ok_or_else(|| {
                    AudioError::InvalidConfig("render capacity overflows usize".into())
                })?,
        )?;
        pending_render.clear();
        Ok(Self {
            capture,
            render,
            processing,
            input_converter,
            output_converter,
            logical_output_converter,
            logical_output_scratch,
            logical_output_format,
            batch_samples,
            converted: allocate_samples(batch_samples.max(input_batch.capacity()))?,
            batch_blocks,
            input_batch,
            input_timestamp: AudioTimestamp::ZERO,
            pending_render,
            render_offset: 0,
            render_timestamp: AudioTimestamp::ZERO,
            discontinuity: false,
            epoch: 0,
            last_sequence: None,
            last_observed_sequence: None,
            input_boundary_armed: false,
            stale_until_sequence: 0,
            stale_batch_samples: 0,
        })
    }

    /// Number of additional capture blocks needed to flush any causal FIR
    /// history retained inside the capture->processing input resampler.
    pub fn input_resampler_flush_blocks(&self) -> usize {
        self.input_converter
            .input_history_frames()
            .div_ceil(self.capture.block_frames.max(1))
    }

    /// Arm a drain barrier covering buffered and incoming samples from
    /// capture blocks with `sequence < boundary_sequence`
    /// (typically `worker.input.claimed_sequence()` plus any input resampler
    /// flush blocks). Once [`Self::input_boundary_drained`] returns true, all
    /// pre-boundary capture samples have been delivered.
    pub fn mark_input_boundary_sequence(&mut self, boundary_sequence: u64) {
        self.input_boundary_armed = true;
        self.stale_until_sequence = boundary_sequence;
        self.stale_batch_samples = self
            .batch_blocks
            .iter()
            .filter(|(seq, _)| *seq < boundary_sequence)
            .map(|(_, len)| *len)
            .sum();
    }

    fn note_observed_sequence(&mut self, sequence: u64) {
        self.last_observed_sequence = Some(
            self.last_observed_sequence
                .map_or(sequence, |prev| prev.max(sequence)),
        );
    }

    fn input_blocks_drained(&self) -> bool {
        if self.stale_until_sequence == 0 {
            return true;
        }
        self.last_observed_sequence
            .is_some_and(|seq| seq.saturating_add(1) >= self.stale_until_sequence)
    }

    /// True once every pre-boundary capture block (`sequence < stale_until_sequence`)
    /// and buffered batch sample marked by [`Self::mark_input_boundary_sequence`]
    /// has been processed.
    pub fn input_boundary_drained(&self) -> bool {
        self.input_boundary_armed && self.input_blocks_drained() && self.stale_batch_samples == 0
    }

    pub fn clear_input_boundary(&mut self) {
        self.input_boundary_armed = false;
        self.stale_until_sequence = 0;
        self.stale_batch_samples = 0;
    }

    pub fn conversion_delay_micros(&self) -> u64 {
        self.input_converter.delay_frames() as u64 * 1_000_000
            / u64::from(self.capture.format.sample_rate)
            + self
                .logical_output_converter
                .as_ref()
                .map_or(0, |converter| {
                    converter.delay_frames() as u64 * 1_000_000
                        / u64::from(self.processing.sample_rate)
                })
            + self.output_converter.delay_frames() as u64 * 1_000_000
                / u64::from(self.logical_output_format.sample_rate)
    }

    /// The model may allocate its result according to its existing contract;
    /// device callbacks and both IO converters do not allocate per block.
    pub fn process_once(
        &mut self,
        worker: &mut WorkerIo,
        schedule: WorkerSchedule,
        process: impl FnOnce(AudioFormat, &[f32]) -> Result<Vec<f32>, AudioError>,
    ) -> Result<(usize, usize), AudioError> {
        self.process_batch_once(worker, schedule, |format, samples, _| {
            process(format, samples)
        })
    }

    /// `discontinuity` is delivered with the first complete batch after lost
    /// capture time. The model must reset its history before processing it.
    pub fn process_batch_once(
        &mut self,
        worker: &mut WorkerIo,
        schedule: WorkerSchedule,
        process: impl FnOnce(AudioFormat, &[f32], bool) -> Result<Vec<f32>, AudioError>,
    ) -> Result<(usize, usize), AudioError> {
        self.process_batch_into(worker, schedule, |format, input, gap, output| {
            *output = process(format, input, gap)?;
            Ok(())
        })
    }

    /// Let a worker poll control requests after waking, even if the very
    /// first arriving capture block will complete an inference batch.
    pub fn needs_input(&self) -> bool {
        self.pending_render.len() - self.render_offset < self.render.block_samples()
            && (self.batch_samples == 0 || self.input_batch.len() < self.batch_samples)
    }

    /// Reuse the conversion buffer across batches. The callback fills the
    /// cleared output with exactly one interleaved sample per input sample.
    pub fn process_batch_into(
        &mut self,
        worker: &mut WorkerIo,
        schedule: WorkerSchedule,
        process: impl FnOnce(AudioFormat, &[f32], bool, &mut Vec<f32>) -> Result<(), AudioError>,
    ) -> Result<(usize, usize), AudioError> {
        let started = std::time::Instant::now();
        self.sync_epoch(worker.input.epoch());
        let published = self.publish_pending(worker, schedule.timeout)?;
        if published > 0
            || self.pending_render.len() - self.render_offset >= self.render.block_samples()
        {
            return Ok((0, published));
        }
        if !worker.output.wait_for_capacity(schedule.timeout) {
            return Err(AudioError::Timeout);
        }
        let remaining = schedule
            .timeout
            .map(|timeout| timeout.saturating_sub(started.elapsed()));
        let input_frames = if self.batch_samples == 0 || self.input_batch.len() < self.batch_samples
        {
            self.receive_input(worker, schedule.input_policy, remaining)?
        } else {
            0
        };
        let target = if self.batch_samples == 0 {
            self.input_batch.len()
        } else {
            self.batch_samples
        };
        if target == 0 || self.input_batch.len() < target {
            return Ok((input_frames, published));
        }
        let converted = &mut self.converted;
        converted.clear();
        process(
            self.processing,
            &self.input_batch[..target],
            self.discontinuity,
            converted,
        )?;
        self.discontinuity = false;
        if converted.len() != target {
            return Err(AudioError::BlockSizeMismatch {
                expected: target,
                actual: converted.len(),
            });
        }
        let batch_timestamp = self.input_timestamp;
        self.input_batch.copy_within(target.., 0);
        self.input_batch.truncate(self.input_batch.len() - target);
        let mut consumed = target;
        while consumed > 0 {
            let (_, count) = self
                .batch_blocks
                .front_mut()
                .expect("buffered samples have a source block");
            let take = consumed.min(*count);
            *count -= take;
            consumed -= take;
            if *count == 0 {
                self.batch_blocks.pop_front();
            }
        }
        self.stale_batch_samples = self.stale_batch_samples.saturating_sub(target);
        self.input_timestamp = self
            .input_timestamp
            .later_by(std::time::Duration::from_secs_f64(
                (target / usize::from(self.processing.channels)) as f64
                    / f64::from(self.processing.sample_rate),
            ));
        if self.render_offset > 0 {
            self.pending_render.copy_within(self.render_offset.., 0);
            self.pending_render
                .truncate(self.pending_render.len() - self.render_offset);
            self.render_offset = 0;
        }
        if self.pending_render.is_empty() {
            self.render_timestamp = batch_timestamp;
        }
        if let Some(converter) = &mut self.logical_output_converter {
            converter.process(converted, &mut self.logical_output_scratch)?;
            self.output_converter
                .process_append(&self.logical_output_scratch, &mut self.pending_render)?;
        } else {
            self.output_converter
                .process_append(converted, &mut self.pending_render)?;
        }
        let remaining = schedule
            .timeout
            .map(|timeout| timeout.saturating_sub(started.elapsed()));
        let emitted = self.publish_pending(worker, remaining)?;
        Ok((input_frames, published + emitted))
    }

    fn reset_history(&mut self) {
        self.last_sequence = None;
        self.input_converter.reset();
        self.output_converter.reset();
        if let Some(converter) = &mut self.logical_output_converter {
            converter.reset();
        }
        self.input_batch.clear();
        self.batch_blocks.clear();
        self.input_timestamp = AudioTimestamp::ZERO;
        self.pending_render.clear();
        self.render_offset = 0;
        self.render_timestamp = AudioTimestamp::ZERO;
        self.discontinuity = true;
        // All buffered pre-boundary batch samples were just discarded, while
        // any armed barrier and remaining queued capture blocks stay tracked
        // so a discontinuity during drain never silently drops recalibration.
        self.stale_batch_samples = 0;
    }

    fn sync_epoch(&mut self, epoch: u64) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.reset_history();
        }
    }

    fn receive_input(
        &mut self,
        worker: &mut WorkerIo,
        policy: WorkerInputPolicy,
        timeout: Option<std::time::Duration>,
    ) -> Result<usize, AudioError> {
        if !worker.input.wait_for_data(timeout) {
            return Err(AudioError::Timeout);
        }
        if policy == WorkerInputPolicy::Latest {
            worker.input.discard_stale();
        }
        let input = worker.input.try_acquire()?;
        let sequence = input.sequence();
        let epoch = input.capture_epoch();
        self.sync_epoch(epoch);
        if input.epoch != epoch {
            self.note_observed_sequence(sequence);
            return Ok(0);
        }
        let timestamp = input
            .timestamp()
            .earlier_by(std::time::Duration::from_micros(
                self.conversion_delay_micros(),
            ));
        if self
            .last_sequence
            .is_some_and(|previous| sequence != previous.wrapping_add(1))
        {
            self.reset_history();
        }
        self.last_sequence = Some(sequence);
        self.note_observed_sequence(sequence);
        let before = self.input_batch.len();
        self.input_converter
            .process_append(input.samples(), &mut self.input_batch)?;
        let added = self.input_batch.len() - before;
        if added > 0 {
            self.batch_blocks.push_back((sequence, added));
        }
        if self.input_boundary_armed && sequence < self.stale_until_sequence {
            self.stale_batch_samples += added;
        }
        let input_frames = input.samples().len() / usize::from(self.capture.format.channels);
        drop(input);
        if self.input_batch.len() == before {
            return Ok(input_frames);
        }
        if before == 0 {
            self.input_timestamp = timestamp;
        } else if timestamp.is_set() {
            // Re-anchor the batch timestamp to the latest capture block minus
            // the buffered prefix duration so non-integer resampling ratios
            // cannot accumulate unbounded timestamp drift across long sessions.
            let prefix_frames = before / usize::from(self.processing.channels).max(1);
            let prefix_duration = std::time::Duration::from_secs_f64(
                prefix_frames as f64 / f64::from(self.processing.sample_rate.max(1)),
            );
            self.input_timestamp = timestamp.earlier_by(prefix_duration);
        }
        Ok(input_frames)
    }

    fn publish_pending(
        &mut self,
        worker: &mut WorkerIo,
        timeout: Option<std::time::Duration>,
    ) -> Result<usize, AudioError> {
        let started = std::time::Instant::now();
        let slot_samples = self.render.block_samples();
        let mut frames = 0;
        while self.pending_render.len() - self.render_offset >= slot_samples {
            let remaining = timeout.map(|timeout| timeout.saturating_sub(started.elapsed()));
            if !worker.output.wait_for_capacity(remaining) {
                return Ok(frames);
            }
            if worker.input.epoch() != self.epoch {
                self.sync_epoch(worker.input.epoch());
                break;
            }
            let mut lease = worker.output.try_acquire_at(self.render_timestamp)?;
            lease.epoch = self.epoch;
            lease.samples_mut().copy_from_slice(
                &self.pending_render[self.render_offset..self.render_offset + slot_samples],
            );
            lease.commit();
            self.render_offset += slot_samples;
            frames += self.render.block_frames;
            self.render_timestamp = self.render_timestamp.later_by(self.render.block_duration());
        }
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn format(rate: u32, channels: u16) -> AudioFormat {
        AudioFormat {
            sample_rate: rate,
            channels,
        }
    }

    #[test]
    fn model_output_tail_survives_full_queue_and_timeout() {
        use super::super::{StreamIo, StreamQueueConfig};
        let stream = StreamConfig {
            format: format(16000, 1),
            block_frames: 160,
            queue_blocks: 3,
        };
        let (mut device, mut worker) =
            StreamIo::new_with_queue_config(stream, StreamQueueConfig::new(3, 2))
                .unwrap()
                .split();
        let mut adapter =
            DuplexWorkerAdapter::with_batch_frames(&worker, stream.format, stream.format, 480)
                .unwrap();
        let schedule = WorkerSchedule {
            timeout: Some(std::time::Duration::ZERO),
            ..Default::default()
        };
        let mut calls = 0;
        for value in [1., 2., 3.] {
            device.input.try_push(&vec![value; 160]).unwrap();
            adapter
                .process_once(&mut worker, schedule, |_, samples| {
                    calls += 1;
                    Ok(samples.to_vec())
                })
                .unwrap();
        }
        assert_eq!(calls, 1);
        assert_eq!(device.output.try_pop().unwrap().samples, vec![1.; 160]);
        assert_eq!(device.output.try_pop().unwrap().samples, vec![2.; 160]);
        let emitted = adapter
            .process_once(&mut worker, schedule, |_, _| {
                panic!("retained output must flush before new input")
            })
            .unwrap();
        assert_eq!(emitted, (0, 160));
        assert_eq!(device.output.try_pop().unwrap().samples, vec![3.; 160]);
        assert_eq!(worker.stats().output.dropped_full, 0);
    }

    #[test]
    fn gap_discards_queued_input_unprimed_render_and_late_publication() {
        use super::super::{StreamIo, StreamQueueConfig};
        let stream = StreamConfig {
            format: format(16000, 1),
            block_frames: 16,
            queue_blocks: 3,
        };
        let (mut device, mut worker) = StreamIo::new_with_queue_config(
            stream,
            StreamQueueConfig::new(2, 3).with_render_prefill(3),
        )
        .unwrap()
        .split();
        let mut adapter = DuplexWorkerAdapter::new(&worker, stream.format).unwrap();
        worker.output.try_push(&[1.; 16]).unwrap();
        let mut late = worker.output.try_acquire().unwrap();
        late.samples_mut().fill(1.);
        device.input.try_push(&[1.; 16]).unwrap();
        device.input.try_push(&[1.; 16]).unwrap();
        assert!(matches!(
            device.input.try_push(&[1.; 16]),
            Err(AudioError::QueueFull)
        ));
        assert!(!device.output.ready_for_playback());
        assert!(device.output.is_empty());
        late.commit();
        assert!(!device.output.ready_for_playback());
        assert!(device.output.is_empty());
        let schedule = WorkerSchedule {
            timeout: Some(std::time::Duration::ZERO),
            ..Default::default()
        };
        for _ in 0..2 {
            adapter
                .process_batch_once(&mut worker, schedule, |_, _, _| panic!("obsolete input"))
                .unwrap();
        }
        for i in 0..3 {
            device.input.try_push(&[2.; 16]).unwrap();
            adapter
                .process_batch_once(&mut worker, schedule, |_, samples, gap| {
                    assert_eq!(gap, i == 0);
                    Ok(samples.to_vec())
                })
                .unwrap();
            assert_eq!(device.output.ready_for_playback(), i == 2);
        }
        assert_eq!(device.output.try_pop().unwrap().samples, [2.; 16]);
    }

    #[test]
    fn gap_cancels_backpressured_tail_and_inflight_batch() {
        use super::super::{StreamIo, StreamQueueConfig};
        let stream = StreamConfig {
            format: format(16000, 1),
            block_frames: 16,
            queue_blocks: 2,
        };
        let (mut device, mut worker) =
            StreamIo::new_with_queue_config(stream, StreamQueueConfig::new(2, 1))
                .unwrap()
                .split();
        let mut adapter =
            DuplexWorkerAdapter::with_batch_frames(&worker, stream.format, stream.format, 32)
                .unwrap();
        let schedule = WorkerSchedule {
            timeout: Some(std::time::Duration::ZERO),
            ..Default::default()
        };
        for i in 0..4 {
            if i == 2 {
                device.input.mark_discontinuity();
                assert!(device.output.try_pop().is_err());
            }
            device.input.try_push(&[1.; 16]).unwrap();
            adapter
                .process_batch_once(&mut worker, schedule, |_, samples, gap| {
                    assert_eq!(gap, i == 3);
                    if gap {
                        device.input.mark_discontinuity();
                    }
                    Ok(samples.to_vec())
                })
                .unwrap();
        }
        assert!(device.output.is_empty());
        assert!(adapter.pending_render.is_empty());
    }

    #[test]
    fn discontinuity_discards_partial_batch_and_notifies_model_once() {
        use super::super::{StreamIo, StreamQueueConfig};
        let stream = StreamConfig {
            format: format(16000, 1),
            block_frames: 160,
            queue_blocks: 4,
        };
        let (mut device, mut worker) =
            StreamIo::new_with_queue_config(stream, StreamQueueConfig::new(4, 8))
                .unwrap()
                .split();
        let mut adapter =
            DuplexWorkerAdapter::with_batch_frames(&worker, stream.format, stream.format, 480)
                .unwrap();
        let mut observed = Vec::new();
        for index in 0..8 {
            if index == 2 {
                device.input.mark_discontinuity();
            }
            let value = if index < 2 { 1. } else { 2. };
            device.input.try_push(&vec![value; 160]).unwrap();
            adapter
                .process_batch_once(&mut worker, WorkerSchedule::default(), |_, samples, gap| {
                    observed.push(gap);
                    assert_eq!(samples, vec![2.; 480]);
                    Ok(samples.to_vec())
                })
                .unwrap();
        }
        assert_eq!(observed, [true, false]);
    }
    fn run(input_rate: u32, output_rate: u32, samples: &[f32], chunks: usize) -> Vec<f32> {
        let mut converter =
            StreamingFormatConverter::new(format(input_rate, 1), format(output_rate, 1), chunks)
                .unwrap();
        let mut scratch = Vec::with_capacity(converter.output_capacity_samples());
        let mut result = Vec::new();
        for chunk in samples.chunks(chunks) {
            converter.process(chunk, &mut scratch).unwrap();
            result.extend_from_slice(&scratch);
        }
        result
    }
    #[test]
    fn channel_routing_is_normalized_and_same_layout_preserves_channels() {
        for (source, destination, expected) in [
            (2, 1, vec![0.5, -0.25]),
            (
                2,
                4,
                vec![0.5; 4].into_iter().chain(vec![-0.25; 4]).collect(),
            ),
            (2, 2, vec![1., 0., -1., 0.5]),
        ] {
            let mut converter =
                StreamingFormatConverter::new(format(16000, source), format(16000, destination), 2)
                    .unwrap();
            let mut output = Vec::with_capacity(converter.output_capacity_samples());
            converter.process(&[1., 0., -1., 0.5], &mut output).unwrap();
            assert_eq!(output, expected);
        }
    }
    #[test]
    fn fractional_phase_and_history_are_independent_of_callback_boundaries() {
        let input: Vec<_> = (0..48000).map(|i| (i as f32 * 0.137).sin()).collect();
        for rates in [
            (16000, 48000),
            (48000, 16000),
            (48000, 44100),
            (44100, 48000),
        ] {
            let expected = run(rates.0, rates.1, &input, input.len());
            let actual = run(rates.0, rates.1, &input, 137);
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 0.002)
            );
            assert!(
                (actual.len() as f64 - input.len() as f64 * rates.1 as f64 / rates.0 as f64).abs()
                    <= 1.
            );
        }
    }
    #[test]
    fn downsampling_rejects_out_of_band_signal() {
        let input: Vec<_> = (0..48000)
            .map(|i| (2. * std::f32::consts::PI * 12000. * i as f32 / 48000.).sin())
            .collect();
        let output = run(48000, 16000, &input, 480);
        let rms =
            (output[100..].iter().map(|x| x * x).sum::<f32>() / (output.len() - 100) as f32).sqrt();
        assert!(rms < 0.005, "aliased RMS {rms}");
    }
    #[test]
    fn reset_clears_history_and_process_reuses_preallocated_storage() {
        let mut converter =
            StreamingFormatConverter::new(format(16000, 2), format(48000, 1), 160).unwrap();
        let mut output = Vec::with_capacity(converter.output_capacity_samples());
        let capacity = converter.history.capacity();
        converter.process(&[1.; 320], &mut output).unwrap();
        converter.reset();
        converter.process(&[0.; 320], &mut output).unwrap();
        assert!(output.iter().all(|x| *x == 0.));
        assert_eq!(converter.history.capacity(), capacity);
        assert!(matches!(
            converter.process(&[0.], &mut output),
            Err(AudioError::PartialFrame)
        ));
    }

    #[test]
    fn duplex_worker_routes_different_rates_and_channels_without_duration_drift() {
        use super::super::{StreamIo, StreamQueueConfig};
        let reference = StreamConfig {
            format: format(48000, 1),
            block_frames: 512,
            queue_blocks: 3,
        };
        for (input, output) in [
            (format(16000, 2), format(48000, 1)),
            (format(48000, 1), format(16000, 2)),
            (format(44100, 2), format(48000, 6)),
        ] {
            let capture = reference.for_endpoint(input).unwrap();
            let render = reference.for_endpoint(output).unwrap();
            let io = StreamIo::new_duplex(capture, render, StreamQueueConfig::new(3, 3)).unwrap();
            let (mut device, mut worker) = io.split();
            let mut adapter =
                DuplexWorkerAdapter::with_formats(&worker, format(48000, 1), format(44100, 2))
                    .unwrap();
            let samples = vec![0.5; capture.block_samples()];
            let mut total_frames = 0;
            let mut steady = Vec::new();
            for block in 0..200 {
                device.input.try_push(&samples).unwrap();
                adapter
                    .process_once(&mut worker, WorkerSchedule::default(), |_, samples| {
                        Ok(samples.to_vec())
                    })
                    .unwrap();
                while let Ok(lease) = device.output.try_acquire() {
                    total_frames += lease.samples().len() / usize::from(output.channels);
                    if block > 5 {
                        steady.extend_from_slice(lease.samples());
                    }
                }
            }
            let expected = 200. * capture.block_frames as f64 * output.sample_rate as f64
                / input.sample_rate as f64;
            assert!(
                (total_frames as f64 - expected).abs() <= render.block_frames as f64 + 8.,
                "{input:?} -> {output:?}: {total_frames} != {expected}"
            );
            assert!(steady.iter().all(|value| (value - 0.5).abs() < 0.002));
            assert_eq!(worker.stats().output.dropped_full, 0);
        }
    }

    #[test]
    fn full_render_queue_does_not_consume_capture() {
        use super::super::{StreamIo, StreamQueueConfig};
        let capture = StreamConfig {
            format: format(16000, 2),
            block_frames: 160,
            queue_blocks: 1,
        };
        let render = capture.for_endpoint(format(48000, 1)).unwrap();
        let (mut device, mut worker) =
            StreamIo::new_duplex(capture, render, StreamQueueConfig::symmetric(1))
                .unwrap()
                .split();
        worker
            .output
            .try_push(&vec![0.; render.block_samples()])
            .unwrap();
        device
            .input
            .try_push(&vec![0.; capture.block_samples()])
            .unwrap();
        let mut adapter = DuplexWorkerAdapter::new(&worker, format(48000, 1)).unwrap();
        assert!(matches!(
            adapter.process_once(
                &mut worker,
                WorkerSchedule {
                    timeout: Some(std::time::Duration::ZERO),
                    ..WorkerSchedule::default()
                },
                |_, _| panic!("must not process a backpressured stream")
            ),
            Err(AudioError::Timeout)
        ));
        assert_eq!(worker.stats().input.queued_blocks, 1);
    }

    #[test]
    fn block_sinc_resampler_preserves_dc_exact_lengths_and_equal_rate_bypass() {
        for (in_rate, out_rate) in [
            (40_000, 48_000),
            (40_000, 44_100),
            (32_000, 48_000),
            (32_000, 44_100),
            (48_000, 44_100),
            (48_000, 48_000),
            (40_000, 44_101), // exercises non-exact quantized phase fallback
        ] {
            let mut resampler = BlockSincResampler::new(in_rate, out_rate).unwrap();
            let input = vec![0.75_f32; 4_000];
            let out = resampler.process(&input);
            let expected = BlockSincResampler::resampled_len(input.len(), in_rate, out_rate);
            assert_eq!(out.len(), expected, "{in_rate}->{out_rate}");
            let max_err = out
                .iter()
                .map(|&s| (s - 0.75).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-5,
                "{in_rate}->{out_rate} DC error too high: {max_err}"
            );
            if in_rate == out_rate {
                assert_eq!(out, input);
            }
        }
        // Tiny/edge lengths (including 1 sample, empty, and 0-output decimation) match `resampled_len`.
        let mut r = BlockSincResampler::new(40_000, 48_000).unwrap();
        assert!(r.process(&[]).is_empty());
        let single = r.process(&[0.5]);
        assert_eq!(single.len(), 1);
        assert!((single[0] - 0.5).abs() < 1e-5);
        let mut dec = BlockSincResampler::new(48_000, 16_000).unwrap();
        assert_eq!(BlockSincResampler::resampled_len(1, 48_000, 16_000), 0);
        assert!(dec.process(&[0.5]).is_empty());
        // Downsampling anti-aliasing: 12 kHz at 48 kHz must be rejected when downsampling to 16 kHz.
        let high_tone: Vec<f32> = (0..4_800)
            .map(|i| (2.0 * PI * 12_000.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let decimated = dec.process(&high_tone);
        assert_eq!(decimated.len(), 1_600);
        let rms = (decimated[100..1_500].iter().map(|s| s * s).sum::<f32>() / 1_400.0).sqrt();
        assert!(
            rms < 0.001,
            "aliased 12 kHz energy on 48->16 kHz decimation: {rms}"
        );
    }

    #[test]
    fn block_sinc_resampler_has_zero_group_delay_and_suppresses_upsampling_images() {
        // Impulse alignment: impulse at 200 @ 40 kHz (5.0 ms) must peak at 240 @ 48 kHz (5.0 ms).
        let mut impulse = vec![0.0_f32; 1_000];
        impulse[200] = 1.0;
        let mut resampler = BlockSincResampler::new(40_000, 48_000).unwrap();
        let response = resampler.process(&impulse);
        let peak_idx = response
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(
            peak_idx, 240,
            "centered sinc resampler must introduce zero group delay"
        );

        // Spectral imaging test: 10 kHz tone at 40 kHz upsampled to 48 kHz.
        // Linear interpolation leaves a strong ~18 kHz mirror image (48 - (40 - 10) = 18 kHz);
        // 64-tap Blackman-windowed sinc must attenuate it by > 60 dB while keeping 10 kHz unity.
        let in_samples: Vec<f32> = (0..4_000)
            .map(|i| (2.0 * PI * 10_000.0 * i as f64 / 40_000.0).sin() as f32)
            .collect();
        let upsampled = resampler.process(&in_samples);
        assert_eq!(upsampled.len(), 4_800);
        // Measure interior [200..4600] away from edge reflection.
        let measure_tone_amp = |signal: &[f32], freq_hz: f64, sr: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let n = signal.len() as f64;
            for (idx, &s) in signal.iter().enumerate() {
                let phase = 2.0 * PI * freq_hz * idx as f64 / sr;
                re += f64::from(s) * phase.cos();
                im += f64::from(s) * phase.sin();
            }
            2.0 * (re * re + im * im).sqrt() / n
        };
        let interior = &upsampled[200..4_600];
        let fundamental = measure_tone_amp(interior, 10_000.0, 48_000.0);
        let image_18k = measure_tone_amp(interior, 18_000.0, 48_000.0);
        assert!(
            (fundamental - 1.0).abs() < 0.01,
            "10 kHz passband fundamental should stay near unity: {fundamental}"
        );
        assert!(
            image_18k < 0.001,
            "18 kHz upsampling image should be suppressed > 60 dB: {image_18k}"
        );
    }

    #[test]
    fn delayed_boundary_counts_only_pre_request_buffered_blocks() {
        use super::super::{BlockAssembler, StreamIo, StreamQueueConfig};
        let stream = StreamConfig {
            format: AudioFormat::MONO_48K,
            block_frames: 480,
            queue_blocks: 4,
        };
        let (mut device, mut worker) =
            StreamIo::new_with_queue_config(stream, StreamQueueConfig::new(4, 4))
                .unwrap()
                .split();
        let mut adapter =
            DuplexWorkerAdapter::with_batch_frames(&worker, stream.format, stream.format, 12000)
                .unwrap();
        let mut assembler = BlockAssembler::new(stream).unwrap();
        let horizon = worker.input.claimed_sequence_handle();
        let before = horizon.claimed_sequence();
        assembler.push(&[0.9; 960], &mut device.input).unwrap();
        for _ in 0..2 {
            adapter
                .receive_input(
                    &mut worker,
                    WorkerInputPolicy::Fifo,
                    Some(std::time::Duration::ZERO),
                )
                .unwrap();
        }
        adapter.mark_input_boundary_sequence(before);
        assert!(adapter.input_boundary_drained());
        adapter.mark_input_boundary_sequence(before + 1);
        assert_eq!(adapter.stale_batch_samples, 480);
        adapter.reset_history();
        assert!(adapter.batch_blocks.is_empty());
        assert!(adapter.input_boundary_drained());
    }

    #[test]
    fn in_flight_multi_block_capture_callback_cannot_cross_recalibration_barrier() {
        use super::super::{BlockAssembler, StreamIo, StreamQueueConfig};
        use std::sync::{Arc, Condvar, Mutex};

        // Exact reproduction of an in-flight 52-block voiced capture callback
        // preempted after publishing its 1st block while the worker holds 23
        // blocks in a 25-block batch and arms a recalibration barrier.
        let stream = StreamConfig {
            format: AudioFormat::MONO_48K,
            block_frames: 480,
            queue_blocks: 64,
        };
        let (mut device, mut worker) =
            StreamIo::new_with_queue_config(stream, StreamQueueConfig::new(64, 64))
                .unwrap()
                .split();
        let mut adapter = DuplexWorkerAdapter::with_batch_frames(
            &worker,
            AudioFormat::MONO_48K,
            AudioFormat::MONO_48K,
            25 * 480,
        )
        .unwrap();
        let schedule = WorkerSchedule {
            input_policy: WorkerInputPolicy::Fifo,
            timeout: Some(std::time::Duration::from_millis(50)),
        };

        // Step 1: Queue 23 blocks (sequences 0..22) and pull them into adapter.input_batch.
        let mut assembler = BlockAssembler::new(stream).unwrap();
        let prefix = vec![0.5_f32; 23 * 480];
        assert_eq!(assembler.push(&prefix, &mut device.input).unwrap(), 23);
        let mut batches_processed = 0usize;
        for _ in 0..23 {
            adapter
                .process_batch_into(&mut worker, schedule, |_fmt, input, _gap, out| {
                    batches_processed += 1;
                    out.extend_from_slice(input);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(
            batches_processed, 0,
            "23 blocks must stay buffered inside batch 1"
        );

        // Step 2: Launch a single 52-block voiced callback that pauses right
        // after publishing its 1st block (sequence 23) before publishing 24..74.
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let producer_gate = Arc::clone(&gate);
        let producer_thread = std::thread::spawn(move || {
            let voiced_callback = vec![0.5_f32; 52 * 480];
            let pushed = assembler
                .push_at_with_hook(
                    &voiced_callback,
                    &mut device.input,
                    AudioTimestamp::ZERO,
                    |count| {
                        if count == 1 {
                            let (lock, cv) = &*producer_gate;
                            let mut state = lock.lock().unwrap();
                            state.0 = true; // signal paused after block 1
                            cv.notify_all();
                            while !state.1 {
                                state = cv.wait(state).unwrap();
                            }
                        }
                    },
                )
                .unwrap();
            assert_eq!(pushed, 52);
            // Step 4b: Supply only silence afterward.
            let silence = vec![0.0_f32; 10 * 480];
            assert_eq!(assembler.push(&silence, &mut device.input).unwrap(), 10);
            device
        });

        // Wait until block 1 of the 52-block callback is published and producer is paused.
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            while !state.0 {
                state = cv.wait(state).unwrap();
            }
        }

        // Step 3: Arm the recalibration barrier while the producer is paused mid-callback.
        let claimed = worker.input.claimed_sequence();
        assert_eq!(
            claimed, 75,
            "claimed_sequence must already cover all 52 blocks of the in-flight callback (23 + 52)"
        );
        adapter.mark_input_boundary_sequence(claimed);
        assert!(!adapter.input_boundary_drained());

        // Step 4a: Resume producer so blocks 24..74 + silence 75..84 are published.
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            state.1 = true;
            cv.notify_all();
        }
        let mut device = producer_thread.join().unwrap();

        // Step 5: Drain all 3 voiced batches (75 blocks = 3 * 25). The barrier
        // MUST stay armed after batch 1 and batch 2, and drain ONLY after batch 3!
        let mut drained_at_batch = None;
        for _ in 0..200 {
            while device.output.try_acquire().is_ok() {}
            let _ = adapter.process_batch_into(&mut worker, schedule, |_fmt, input, _gap, out| {
                batches_processed += 1;
                out.extend_from_slice(input);
                Ok(())
            });
            if adapter.input_boundary_drained() {
                drained_at_batch = Some(batches_processed);
                break;
            }
        }
        assert_eq!(
            drained_at_batch,
            Some(3),
            "recalibration barrier must wait for all 3 batches (23 prefix + 52 in-flight callback blocks = 75)"
        );
    }
}
