use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use vocal_types::AudioChunk;

use super::config::StreamConfig;
use super::error::AudioError;
use super::timing::AudioTimestamp;
use super::wake::AudioWake;

#[repr(align(64))]
struct CachePadded<T>(T);

impl<T> Deref for CachePadded<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

struct RingSlot {
    epoch: UnsafeCell<u64>,
    sequence: UnsafeCell<u64>,
    timestamp: UnsafeCell<AudioTimestamp>,
}

struct RingInner {
    config: StreamConfig,
    prefill_blocks: usize,
    /// One allocation per ring keeps slot samples contiguous. The producer
    /// and consumer still own disjoint ranges through the SPSC cursors.
    arena: Box<[UnsafeCell<f32>]>,
    slots: Box<[RingSlot]>,
    wake: CachePadded<AudioWake>,
    space_wake: CachePadded<AudioWake>,
    write: CachePadded<AtomicUsize>,
    read: CachePadded<AtomicUsize>,
    next_sequence: AtomicU64,
    claimed_sequence: CachePadded<AtomicU64>,
    pushed: CachePadded<AtomicU64>,
    popped: CachePadded<AtomicU64>,
    dropped_full: CachePadded<AtomicU64>,
    dropped_stale: CachePadded<AtomicU64>,
    high_water: CachePadded<AtomicUsize>,
}

// A slot's samples and metadata belong to the producer until publication,
// and then to the consumer until release. The acquire/release cursor pairs
// enforce that handoff for every UnsafeCell in this allocation.
unsafe impl Sync for RingInner {}

impl RingInner {
    fn new(config: StreamConfig, prefill_blocks: usize) -> Result<Arc<Self>, AudioError> {
        let config = config.validate()?;
        if prefill_blocks > config.queue_blocks {
            return Err(AudioError::InvalidConfig(
                "prefill exceeds ring capacity".into(),
            ));
        }
        let sample_count = config
            .queue_blocks
            .checked_mul(config.block_samples())
            .ok_or_else(|| AudioError::InvalidConfig("ring arena size overflows usize".into()))?;
        let mut arena = Vec::new();
        arena
            .try_reserve_exact(sample_count)
            .map_err(|error| AudioError::AllocationFailed(error.to_string()))?;
        arena.resize_with(sample_count, || UnsafeCell::new(0.0));
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(config.queue_blocks)
            .map_err(|error| AudioError::AllocationFailed(error.to_string()))?;
        for _ in 0..config.queue_blocks {
            slots.push(RingSlot {
                epoch: UnsafeCell::new(0),
                sequence: UnsafeCell::new(0),
                timestamp: UnsafeCell::new(AudioTimestamp::ZERO),
            });
        }
        let slots = slots.into_boxed_slice();
        Ok(Arc::new(Self {
            config,
            prefill_blocks,
            arena: arena.into_boxed_slice(),
            slots,
            wake: CachePadded(AudioWake::new()),
            space_wake: CachePadded(AudioWake::new()),
            write: CachePadded(AtomicUsize::new(0)),
            read: CachePadded(AtomicUsize::new(0)),
            next_sequence: AtomicU64::new(0),
            claimed_sequence: CachePadded(AtomicU64::new(0)),
            pushed: CachePadded(AtomicU64::new(0)),
            popped: CachePadded(AtomicU64::new(0)),
            dropped_full: CachePadded(AtomicU64::new(0)),
            dropped_stale: CachePadded(AtomicU64::new(0)),
            high_water: CachePadded(AtomicUsize::new(0)),
        }))
    }

    // Cursors cover two laps so full and empty have distinct representations.
    // Wrapping at an exact multiple of capacity keeps adjacent publications in
    // different slots even when the configured capacity is not a power of two.
    fn advance(&self, cursor: usize) -> usize {
        let next = cursor + 1;
        if next == 2 * self.slots.len() {
            0
        } else {
            next
        }
    }

    fn distance(&self, write: usize, read: usize) -> usize {
        if write >= read {
            write - read
        } else {
            2 * self.slots.len() - (read - write)
        }
    }

    fn slot_samples(&self, index: usize) -> *mut [f32] {
        let len = self.config.block_samples();
        let start = (index % self.slots.len()) * len;
        // UnsafeCell is transparent. Keep allocation-wide provenance while
        // forming a pointer to just the slot owned by the calling endpoint.
        let ptr = self
            .arena
            .as_ptr()
            .wrapping_add(start)
            .cast::<f32>()
            .cast_mut();
        std::ptr::slice_from_raw_parts_mut(ptr, len)
    }

    fn try_write(&self, samples: &[f32], timestamp: AudioTimestamp) -> Result<u64, AudioError> {
        if samples.len() != self.config.block_samples() {
            return Err(AudioError::BlockSizeMismatch {
                expected: self.config.block_samples(),
                actual: samples.len(),
            });
        }

        let sequence = self.next_sequence.fetch_add(1, Ordering::Relaxed);
        let write = self.write.0.load(Ordering::Relaxed);
        let read = self.read.0.load(Ordering::Acquire);
        if self.distance(write, read) >= self.slots.len() {
            self.dropped_full.0.fetch_add(1, Ordering::Relaxed);
            return Err(AudioError::QueueFull);
        }

        // SAFETY: only the single producer can reach this slot while the
        // write index has not been published.
        unsafe {
            (&mut *self.slot_samples(write)).copy_from_slice(samples);
            let slot = &self.slots[write % self.slots.len()];
            *slot.sequence.get() = sequence;
            *slot.timestamp.get() = timestamp;
        }
        self.pushed.0.fetch_add(1, Ordering::Relaxed);
        let next = self.advance(write);
        self.update_high_water(next);
        self.claimed_sequence
            .0
            .fetch_max(sequence.wrapping_add(1), Ordering::Release);
        self.write.0.store(next, Ordering::Release);
        self.wake.notify();
        Ok(sequence)
    }

    fn update_high_water(&self, write: usize) {
        let read = self.read.0.load(Ordering::Acquire);
        let depth = self.distance(write, read).min(self.slots.len());
        let mut current = self.high_water.0.load(Ordering::Relaxed);
        while depth > current {
            match self.high_water.0.compare_exchange_weak(
                current,
                depth,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(next) => current = next,
            }
        }
    }

    fn try_read<R>(&self, read_fn: impl FnOnce(&[f32], u64) -> R) -> Result<R, AudioError> {
        let read = self.read.0.load(Ordering::Relaxed);
        let write = self.write.0.load(Ordering::Acquire);
        if read == write {
            return Err(AudioError::QueueEmpty);
        }

        // SAFETY: the acquire load observes the producer's release store. The
        // producer cannot reuse this slot until the read index is published
        // below.
        let result = unsafe {
            let samples = &*self.slot_samples(read);
            let slot = &self.slots[read % self.slots.len()];
            read_fn(samples, *slot.sequence.get())
        };
        self.popped.0.fetch_add(1, Ordering::Relaxed);
        self.read.0.store(self.advance(read), Ordering::Release);
        if self.distance(write, read) >= self.slots.len() {
            self.space_wake.notify();
        }
        Ok(result)
    }

    fn stats(&self, queued_blocks: usize) -> AudioRingStats {
        AudioRingStats {
            queued_blocks,
            pushed: self.pushed.0.load(Ordering::Relaxed),
            popped: self.popped.0.load(Ordering::Relaxed),
            dropped_full: self.dropped_full.0.load(Ordering::Relaxed),
            dropped_stale: self.dropped_stale.0.load(Ordering::Relaxed),
            high_water_blocks: self.high_water.0.load(Ordering::Relaxed),
        }
    }
}

/// Snapshot of queue activity. Counters are monotonic for the lifetime of a
/// ring; `queued_blocks` is the current approximate depth.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AudioRingStats {
    pub queued_blocks: usize,
    pub pushed: u64,
    pub popped: u64,
    pub dropped_full: u64,
    pub dropped_stale: u64,
    pub high_water_blocks: usize,
}

impl AudioRingStats {
    pub fn queued_frames(self, block_frames: usize) -> Option<usize> {
        self.queued_blocks.checked_mul(block_frames)
    }

    pub fn high_water_frames(self, block_frames: usize) -> Option<usize> {
        self.high_water_blocks.checked_mul(block_frames)
    }
}

/// A read-only snapshot of both queues at an endpoint boundary.
///
/// `estimated_queue_latency` covers audio currently waiting in the two rings.
/// It intentionally excludes device safety buffers and model execution time;
/// those require backend timestamps or a hardware loopback measurement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AudioIoStats {
    pub input: AudioRingStats,
    pub output: AudioRingStats,
}

impl AudioIoStats {
    pub fn queued_frames(self, config: StreamConfig) -> Option<usize> {
        self.input
            .queued_frames(config.block_frames)?
            .checked_add(self.output.queued_frames(config.block_frames)?)
    }

    pub fn estimated_queue_latency(self, config: StreamConfig) -> Duration {
        let blocks = self
            .input
            .queued_blocks
            .saturating_add(self.output.queued_blocks);
        let micros = config
            .block_duration()
            .as_micros()
            .saturating_mul(blocks as u128)
            .min(u64::MAX as u128) as u64;
        Duration::from_micros(micros)
    }
}

/// A bounded, pre-allocated SPSC queue.
///
/// `AudioRing` keeps the original convenient push/pop API for deterministic
/// tests and file-based callers. A device integration should consume it with
/// [`AudioRing::split`] and retain exactly one producer and one consumer.
pub struct AudioRing {
    inner: Arc<RingInner>,
}

impl AudioRing {
    pub fn new(config: StreamConfig) -> Result<Self, AudioError> {
        Self::new_with_prefill(config, 0)
    }

    pub fn new_with_prefill(
        config: StreamConfig,
        prefill_blocks: usize,
    ) -> Result<Self, AudioError> {
        Ok(Self {
            inner: RingInner::new(config, prefill_blocks)?,
        })
    }

    pub fn prefill_blocks(&self) -> usize {
        self.inner.prefill_blocks
    }

    pub fn config(&self) -> StreamConfig {
        self.inner.config
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<(), AudioError> {
        self.push_at(samples, AudioTimestamp::ZERO).map(|_| ())
    }

    pub fn push_at(
        &mut self,
        samples: &[f32],
        timestamp: AudioTimestamp,
    ) -> Result<u64, AudioError> {
        self.inner.try_write(samples, timestamp)
    }

    /// Copies an owned chunk into a pre-allocated slot. The copy happens on
    /// the producer side; no `Vec` is allocated by the queue.
    pub fn push_owned(&mut self, chunk: AudioChunk) -> Result<(), AudioError> {
        if chunk.format != self.config().format {
            return Err(AudioError::InvalidConfig(
                "audio chunk format does not match stream configuration".into(),
            ));
        }
        self.push(&chunk.samples)
    }

    pub fn pop(&mut self) -> Result<AudioChunk, AudioError> {
        let format = self.config().format;
        self.inner.try_read(|samples, sequence| AudioChunk {
            format,
            samples: samples.to_vec(),
            sequence,
        })
    }

    pub fn len(&self) -> usize {
        self.inner.distance(
            self.inner.write.0.load(Ordering::Relaxed),
            self.inner.read.0.load(Ordering::Relaxed),
        )
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> AudioRingStats {
        self.inner.stats(self.len())
    }

    /// Split ownership for a device callback and a worker thread.
    pub fn split(self) -> (AudioProducer, AudioConsumer) {
        self.split_with_capture(None)
    }

    pub(crate) fn split_with_capture(
        self,
        capture: Option<&AudioConsumer>,
    ) -> (AudioProducer, AudioConsumer) {
        let epoch = capture.map_or_else(|| Arc::new(AtomicU64::new(0)), |c| Arc::clone(&c.epoch));
        let config = self.inner.config;
        let write = self.inner.write.0.load(Ordering::Relaxed);
        let read = self.inner.read.0.load(Ordering::Relaxed);
        let next_sequence = self.inner.next_sequence.load(Ordering::Relaxed);
        let claimed_sequence = self
            .inner
            .claimed_sequence
            .0
            .load(Ordering::Acquire)
            .max(next_sequence);
        let primed = self.inner.prefill_blocks == 0;
        (
            AudioProducer {
                inner: Arc::clone(&self.inner),
                config,
                write,
                cached_read: read,
                next_sequence,
                claimed_sequence,
                epoch: Arc::clone(&epoch),
                is_render: capture.is_some(),
            },
            AudioConsumer {
                inner: self.inner,
                config,
                read,
                cached_write: write,
                primed,
                epoch,
                playback_epoch: capture.map(|_| 0),
            },
        )
    }
}

/// The only writer handle a ring should have. All methods are non-blocking.
pub struct AudioProducer {
    inner: Arc<RingInner>,
    config: StreamConfig,
    write: usize,
    cached_read: usize,
    next_sequence: u64,
    claimed_sequence: u64,
    epoch: Arc<AtomicU64>,
    is_render: bool,
}

impl AudioProducer {
    fn publish_claimed_sequence(&mut self, target: u64) {
        if target > self.claimed_sequence {
            self.claimed_sequence = target;
            self.inner
                .claimed_sequence
                .0
                .store(target, Ordering::Release);
        }
    }

    /// Publish an exclusive sequence horizon covering `blocks` upcoming
    /// blocks from an in-flight capture packet before they are pushed one by
    /// one into the ring. Single-producer wait-free store.
    pub fn claim_sequence_horizon(&mut self, blocks: u64) {
        self.publish_claimed_sequence(self.next_sequence.saturating_add(blocks));
    }

    /// Mark lost capture time before publishing the next successful block.
    /// Aborting a reservation or waiting for output space is not audio loss.
    pub fn mark_discontinuity(&mut self) {
        self.next_sequence = self.next_sequence.wrapping_add(1);
        self.publish_claimed_sequence(self.next_sequence);
        if !self.is_render {
            self.epoch.fetch_add(1, Ordering::Release);
        }
    }

    pub fn config(&self) -> StreamConfig {
        self.config
    }

    fn reserve(&mut self) -> Result<(usize, u64), AudioError> {
        let write = self.write;
        if self.inner.distance(write, self.cached_read) >= self.inner.slots.len() {
            self.cached_read = self.inner.read.0.load(Ordering::Acquire);
            if self.inner.distance(write, self.cached_read) >= self.inner.slots.len() {
                return Err(AudioError::QueueFull);
            }
        }
        Ok((write, self.next_sequence))
    }

    /// Reserve one slot. The returned lease exposes the pre-allocated sample
    /// storage and publishes it only when [`AudioWriteLease::commit`] is called.
    pub fn try_acquire(&mut self) -> Result<AudioWriteLease<'_>, AudioError> {
        self.try_acquire_at(AudioTimestamp::ZERO)
    }

    pub fn try_acquire_at(
        &mut self,
        timestamp: AudioTimestamp,
    ) -> Result<AudioWriteLease<'_>, AudioError> {
        let (index, sequence) = self.reserve()?;
        self.claim_sequence_horizon(1);
        Ok(AudioWriteLease {
            epoch: self.epoch.load(Ordering::Acquire),
            producer: self,
            index,
            sequence,
            timestamp,
        })
    }

    pub fn try_push(&mut self, samples: &[f32]) -> Result<u64, AudioError> {
        self.try_push_at(samples, AudioTimestamp::ZERO)
    }

    pub fn try_push_at(
        &mut self,
        samples: &[f32],
        timestamp: AudioTimestamp,
    ) -> Result<u64, AudioError> {
        if samples.len() != self.config.block_samples() {
            return Err(AudioError::BlockSizeMismatch {
                expected: self.config.block_samples(),
                actual: samples.len(),
            });
        }
        self.claim_sequence_horizon(1);
        let (index, sequence) = match self.reserve() {
            Ok(reserved) => reserved,
            Err(AudioError::QueueFull) => {
                self.inner.dropped_full.0.fetch_add(1, Ordering::Relaxed);
                self.mark_discontinuity();
                return Err(AudioError::QueueFull);
            }
            Err(error) => return Err(error),
        };
        let mut lease = AudioWriteLease {
            epoch: self.epoch.load(Ordering::Acquire),
            producer: self,
            index,
            sequence,
            timestamp,
        };
        lease.samples_mut().copy_from_slice(samples);
        Ok(lease.commit())
    }

    /// Fill a queue slot in place. The callback is only invoked when a slot is
    /// available, so a device callback can avoid a temporary audio buffer.
    pub fn try_write_with(&mut self, fill: impl FnOnce(&mut [f32])) -> Result<u64, AudioError> {
        self.try_write_with_at(fill, AudioTimestamp::ZERO)
    }

    pub fn try_write_with_at(
        &mut self,
        fill: impl FnOnce(&mut [f32]),
        timestamp: AudioTimestamp,
    ) -> Result<u64, AudioError> {
        let mut lease = self.try_acquire_at(timestamp)?;
        fill(lease.samples_mut());
        Ok(lease.commit())
    }

    pub fn available_capacity(&self) -> usize {
        let read = self.inner.read.0.load(Ordering::Acquire);
        self.inner
            .slots
            .len()
            .saturating_sub(self.inner.distance(self.write, read))
    }

    /// Wait until at least one unpublished slot is available. This is meant
    /// for a worker producing output; device callbacks should continue using
    /// the non-blocking acquire methods.
    pub fn wait_for_capacity(&self, timeout: Option<Duration>) -> bool {
        if self.available_capacity() > 0 {
            return true;
        }
        let observed = self.inner.space_wake.generation();
        if self.available_capacity() > 0 {
            return true;
        }
        self.inner.space_wake.wait(observed, timeout) && self.available_capacity() > 0
    }

    pub fn stats(&self) -> AudioRingStats {
        self.inner
            .stats(self.inner.slots.len() - self.available_capacity())
    }

    /// Notify any thread blocked inside [`Self::wait_for_capacity`].
    pub(crate) fn wake_handle(&self) -> RingWakeHandle {
        RingWakeHandle {
            inner: Arc::clone(&self.inner),
            for_space: true,
        }
    }
}

/// Lightweight handle that wakes a thread blocked on ring data or capacity
/// without holding producer/consumer ownership.
#[derive(Clone)]
pub struct RingWakeHandle {
    inner: Arc<RingInner>,
    for_space: bool,
}

impl RingWakeHandle {
    pub fn notify(&self) {
        if self.for_space {
            self.inner.space_wake.notify();
        } else {
            self.inner.wake.notify();
        }
    }
}

/// A producer-side zero-copy reservation. Dropping an uncommitted lease
/// aborts the reservation and leaves the queue index unchanged.
#[must_use = "fill the slot and call commit(), or drop it to abort"]
pub struct AudioWriteLease<'a> {
    pub(crate) epoch: u64,
    producer: &'a mut AudioProducer,
    index: usize,
    sequence: u64,
    timestamp: AudioTimestamp,
}

impl AudioWriteLease<'_> {
    pub fn samples_mut(&mut self) -> &mut [f32] {
        // SAFETY: the producer owns this unpublished slot for the lifetime of
        // the lease; no consumer can observe it until commit.
        unsafe { &mut *self.producer.inner.slot_samples(self.index) }
    }

    pub fn samples(&self) -> &[f32] {
        // SAFETY: the producer owns this unpublished slot for the lifetime of
        // the lease. This read-only view is used only to recover an unusual
        // short packet before the lease is dropped.
        unsafe { &*self.producer.inner.slot_samples(self.index) }
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn timestamp(&self) -> AudioTimestamp {
        self.timestamp
    }

    /// A direct capture read can discover a device discontinuity after it
    /// has acquired this slot. Preserve that gap even if the lease is aborted
    /// and a short packet is subsequently published through the assembler.
    #[cfg(all(windows, feature = "wasapi-backend"))]
    pub(crate) fn mark_discontinuity(&mut self) {
        self.producer.mark_discontinuity();
        self.epoch = self.producer.epoch.load(Ordering::Acquire);
        self.sequence = self.producer.next_sequence;
    }

    pub fn set_timestamp(&mut self, timestamp: AudioTimestamp) {
        self.timestamp = timestamp;
    }

    pub fn commit(self) -> u64 {
        let next = self.producer.inner.advance(self.index);
        let sequence = self.sequence;
        let inner = &self.producer.inner;
        let slot = &inner.slots[self.index % inner.slots.len()];
        // SAFETY: the lease owns the unpublished slot and the sequence is
        // written before the release publication of the write cursor.
        unsafe {
            *slot.sequence.get() = sequence;
            *slot.timestamp.get() = self.timestamp;
            *slot.epoch.get() = self.epoch;
        }
        let pushed = inner.pushed.0.load(Ordering::Relaxed).wrapping_add(1);
        inner.pushed.0.store(pushed, Ordering::Relaxed);
        let slots_len = inner.slots.len();
        let current_high_water = inner.high_water.0.load(Ordering::Relaxed);
        let est_depth = inner
            .distance(next, self.producer.cached_read)
            .min(slots_len);
        if est_depth > current_high_water {
            self.producer.cached_read = inner.read.0.load(Ordering::Acquire);
            let depth = inner
                .distance(next, self.producer.cached_read)
                .min(slots_len);
            if depth > current_high_water {
                inner.high_water.0.store(depth, Ordering::Relaxed);
            }
        }
        let next_sequence = sequence.wrapping_add(1);
        self.producer.publish_claimed_sequence(next_sequence);
        let inner = &self.producer.inner;
        inner.write.0.store(next, Ordering::Release);
        inner.wake.notify();
        self.producer.write = next;
        self.producer.next_sequence = next_sequence;
        sequence
    }
}

impl Drop for AudioWriteLease<'_> {
    fn drop(&mut self) {
        // An aborted reservation is intentionally not published. The next
        // producer reservation reuses and fully overwrites this slot.
    }
}

/// Read-only capture horizon for control-thread requests. No slot access.
#[derive(Clone)]
pub struct ClaimedSequenceReader(Arc<RingInner>);
impl ClaimedSequenceReader {
    pub fn claimed_sequence(&self) -> u64 {
        self.0.claimed_sequence.0.load(Ordering::Acquire)
    }
}

/// The only reader handle a ring should have. All methods are non-blocking.
pub struct AudioConsumer {
    inner: Arc<RingInner>,
    config: StreamConfig,
    read: usize,
    cached_write: usize,
    primed: bool,
    epoch: Arc<AtomicU64>,
    playback_epoch: Option<u64>,
}

impl AudioConsumer {
    pub fn claimed_sequence_handle(&self) -> ClaimedSequenceReader {
        ClaimedSequenceReader(Arc::clone(&self.inner))
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    // A model invocation or a blocked publish can finish after capture has
    // restarted. Skip obsolete slots even below prefill, including late commits.
    fn discard_previous_playback(&mut self) {
        let Some(previous) = self.playback_epoch else {
            return;
        };
        // Use a single bounded snapshot for eviction, prefill and acquisition.
        self.cached_write = self.inner.write.0.load(Ordering::Acquire);
        let epoch = self.epoch();
        if previous != epoch {
            self.reset_priming();
            self.playback_epoch = Some(epoch);
        }
        while self.read != self.cached_write {
            // SAFETY: cached_write only covers slots acquired from the producer.
            let slot = &self.inner.slots[self.read % self.inner.slots.len()];
            if unsafe { *slot.epoch.get() } == epoch {
                break;
            }
            drop(self.acquire_published());
            self.inner.dropped_stale.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Only the consumer changes this local gate; callbacks never lock or wait.
    pub fn ready_for_playback(&mut self) -> bool {
        self.discard_previous_playback();
        if !self.primed {
            if self.playback_epoch.is_none() {
                self.cached_write = self.inner.write.0.load(Ordering::Acquire);
            }
            self.primed =
                self.inner.distance(self.cached_write, self.read) >= self.inner.prefill_blocks;
        }
        self.primed
    }

    /// Re-arm the prefill cushion after a discontinuity or bypass exit so
    /// playback waits for the configured margin before resuming.
    pub fn reset_priming(&mut self) {
        self.primed = self.inner.prefill_blocks == 0;
    }

    pub fn config(&self) -> StreamConfig {
        self.config
    }

    /// Number of committed blocks currently waiting in the ring ahead of this
    /// consumer's read cursor.
    pub fn queued_blocks(&self) -> usize {
        let write = self.inner.write.0.load(Ordering::Acquire);
        self.inner.distance(write, self.read)
    }

    /// Exclusive upper bound of capture block sequences already claimed by the
    /// producer (including committed blocks, partially staged assembler blocks,
    /// and any in-flight multi-block capture callback currently mid-publish).
    pub fn claimed_sequence(&self) -> u64 {
        self.inner.claimed_sequence.0.load(Ordering::Acquire)
    }

    /// Wait for input to become available without taking a mutex in the
    /// producer callback. The queue is checked before and after the observed
    /// generation to avoid a lost wake-up.
    pub fn wait_for_data(&self, timeout: Option<Duration>) -> bool {
        if !self.is_empty() {
            return true;
        }
        let observed = self.inner.wake.generation();
        if !self.is_empty() {
            return true;
        }
        self.inner.wake.wait(observed, timeout) && !self.is_empty()
    }

    pub fn try_acquire(&mut self) -> Result<AudioReadLease<'_>, AudioError> {
        if !self.ready_for_playback() {
            return Err(AudioError::QueueEmpty);
        }
        let read = self.read;
        if read == self.cached_write {
            if self.playback_epoch.is_some() {
                return Err(AudioError::QueueEmpty);
            }
            self.cached_write = self.inner.write.0.load(Ordering::Acquire);
            if read == self.cached_write {
                return Err(AudioError::QueueEmpty);
            }
        }
        Ok(self.acquire_published())
    }

    fn acquire_published(&mut self) -> AudioReadLease<'_> {
        let read = self.read;
        let slot_index = read % self.inner.slots.len();
        // SAFETY: the acquire load above makes the published slot visible.
        let sequence = unsafe { *self.inner.slots[slot_index].sequence.get() };
        let timestamp = unsafe { *self.inner.slots[slot_index].timestamp.get() };
        AudioReadLease {
            epoch: unsafe { *self.inner.slots[slot_index].epoch.get() },
            consumer: self,
            index: read,
            sequence,
            timestamp,
        }
    }

    pub fn try_pop(&mut self) -> Result<AudioChunk, AudioError> {
        let format = self.config.format;
        let lease = self.try_acquire()?;
        let chunk = AudioChunk {
            format,
            samples: lease.samples().to_vec(),
            sequence: lease.sequence(),
        };
        drop(lease);
        Ok(chunk)
    }

    pub fn try_copy_into(&mut self, destination: &mut [f32]) -> Result<u64, AudioError> {
        self.try_copy_into_with_timestamp(destination)
            .map(|(sequence, _)| sequence)
    }

    pub fn try_copy_into_with_timestamp(
        &mut self,
        destination: &mut [f32],
    ) -> Result<(u64, AudioTimestamp), AudioError> {
        if destination.len() != self.config.block_samples() {
            return Err(AudioError::BlockSizeMismatch {
                expected: self.config.block_samples(),
                actual: destination.len(),
            });
        }
        let lease = self.try_acquire()?;
        destination.copy_from_slice(lease.samples());
        let sequence = lease.sequence();
        let timestamp = lease.timestamp();
        drop(lease);
        Ok((sequence, timestamp))
    }

    /// Consume all but the newest queued block and copy that block into the
    /// destination. This is useful for a monitor path where old audio is worse
    /// than a single discontinuity.
    pub fn try_copy_latest_into(&mut self, destination: &mut [f32]) -> Result<u64, AudioError> {
        if destination.len() != self.config.block_samples() {
            return Err(AudioError::BlockSizeMismatch {
                expected: self.config.block_samples(),
                actual: destination.len(),
            });
        }
        self.discard_stale();
        self.try_copy_into(destination)
    }

    /// Drop all but the newest published block. This is a consumer-side
    /// policy: it never lets the producer overwrite a slot that a worker may
    /// still be reading, while allowing a real-time worker to recover from a
    /// temporary scheduling stall without replaying stale audio.
    pub fn discard_stale(&mut self) -> usize {
        let mut discarded = 0;
        while self.len() > 1 {
            if self.try_acquire().is_err() {
                break;
            }
            self.inner.dropped_stale.0.fetch_add(1, Ordering::Relaxed);
            discarded += 1;
        }
        discarded
    }

    pub fn try_read<R>(&mut self, read: impl FnOnce(&[f32], u64) -> R) -> Result<R, AudioError> {
        let lease = self.try_acquire()?;
        let result = read(lease.samples(), lease.sequence());
        drop(lease);
        Ok(result)
    }

    pub fn len(&self) -> usize {
        let write = self.inner.write.0.load(Ordering::Acquire);
        self.inner.distance(write, self.read)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> AudioRingStats {
        self.inner.stats(self.len())
    }

    pub(crate) fn wake_handle(&self) -> RingWakeHandle {
        RingWakeHandle {
            inner: Arc::clone(&self.inner),
            for_space: false,
        }
    }
}

/// A consumer-side zero-copy view. The slot is returned to the producer when
/// this value is dropped.
#[must_use = "keep the lease alive while reading the slot"]
pub struct AudioReadLease<'a> {
    pub(crate) epoch: u64,
    consumer: &'a mut AudioConsumer,
    index: usize,
    sequence: u64,
    timestamp: AudioTimestamp,
}

impl AudioReadLease<'_> {
    pub(crate) fn capture_epoch(&self) -> u64 {
        self.consumer.epoch()
    }

    pub fn samples(&self) -> &[f32] {
        // SAFETY: the consumer owns this published slot until the lease drops.
        unsafe { &*self.consumer.inner.slot_samples(self.index) }
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn timestamp(&self) -> AudioTimestamp {
        self.timestamp
    }
}

impl Drop for AudioReadLease<'_> {
    fn drop(&mut self) {
        let next = self.consumer.inner.advance(self.index);
        let popped = self
            .consumer
            .inner
            .popped
            .0
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        self.consumer
            .inner
            .popped
            .0
            .store(popped, Ordering::Relaxed);
        self.consumer.inner.read.0.store(next, Ordering::Release);
        self.consumer.inner.space_wake.notify();
        self.consumer.read = next;
    }
}
