//! Shared real-time audio core.

#[path = "config.rs"]
mod config;
#[path = "conversion.rs"]
mod conversion;
#[path = "error.rs"]
mod error;
#[path = "format.rs"]
mod format;
#[path = "logging.rs"]
pub(crate) mod logging;
#[path = "ring.rs"]
mod ring;
#[path = "state.rs"]
mod state;
#[path = "stream.rs"]
mod stream;
#[path = "timing.rs"]
mod timing;
#[path = "wake.rs"]
mod wake;

pub use config::*;
pub use conversion::*;
pub use error::*;
pub use format::*;
pub use ring::*;
pub use state::*;
pub use stream::*;
pub use timing::*;

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use vocal_types::AudioFormat;

    fn config() -> StreamConfig {
        StreamConfig {
            format: AudioFormat::MONO_16K,
            block_frames: 2,
            queue_blocks: 2,
        }
    }

    #[test]
    fn non_power_of_two_ring_retains_fifo_and_capacity_across_wraps() {
        let ring = AudioRing::new(StreamConfig {
            queue_blocks: 3,
            ..config()
        })
        .unwrap();
        let (mut producer, mut consumer) = ring.split();
        for sequence in 0..3 {
            producer.try_push(&[sequence as f32; 2]).unwrap();
        }
        for expected in 0..30 {
            assert_eq!(producer.available_capacity(), 0);
            assert_eq!(producer.stats().queued_blocks, 3);
            assert_eq!(consumer.stats().queued_blocks, 3);
            let block = consumer.try_acquire().unwrap();
            assert_eq!(block.sequence(), expected);
            assert_eq!(block.samples(), &[expected as f32; 2]);
            drop(block);
            assert_eq!(producer.available_capacity(), 1);
            assert_eq!(producer.stats().queued_blocks, 2);
            assert_eq!(consumer.stats().queued_blocks, 2);
            producer.try_push(&[(expected + 3) as f32; 2]).unwrap();
        }
    }

    #[test]
    fn config_reports_block_duration_and_rejects_allocation_overflow() {
        assert_eq!(config().block_duration(), Duration::from_micros(125));
        let invalid = StreamConfig {
            block_frames: usize::MAX,
            ..config()
        };
        assert!(matches!(
            invalid.validate(),
            Err(AudioError::InvalidConfig(_))
        ));
    }

    #[test]
    fn complete_io_config_validates_stream_and_directional_queues_once() {
        let io_config = AudioIoConfig::new(config(), StreamQueueConfig::new(3, 2));
        assert_eq!(io_config.validate().unwrap(), io_config);
        assert!(matches!(
            AudioIoConfig::new(config().with_queue_blocks(0), StreamQueueConfig::new(3, 2))
                .validate(),
            Err(AudioError::InvalidConfig(_))
        ));
    }

    #[test]
    fn stream_state_keeps_faults_visible_until_shutdown() {
        let state = StreamState::new();
        assert_eq!(state.status().lifecycle, StreamLifecycle::Created);
        assert!(!state.transition(StreamLifecycle::Running));
        assert_eq!(state.status().lifecycle, StreamLifecycle::Created);
        state.set(StreamLifecycle::Starting);
        state.set(StreamLifecycle::Running);
        assert!(state.record_fault(
            AudioFaultKind::Render,
            Some(AudioFaultDirection::Render),
            "device stopped".into(),
        ));
        assert!(!state.record_fault(
            AudioFaultKind::Render,
            Some(AudioFaultDirection::Render),
            "same device error".into(),
        ));
        assert_eq!(state.status().lifecycle, StreamLifecycle::Failed);
        assert_eq!(state.status().faults, 2);
        let faults = state.take_faults();
        assert_eq!(faults[0].occurrences, 2);
        assert_eq!(faults[0].message, "device stopped");
        assert_eq!(state.status().faults, 2);
        state.set(StreamLifecycle::Stopping);
        assert_eq!(state.status().lifecycle, StreamLifecycle::Failed);
    }

    #[test]
    fn queue_stats_expose_a_latency_budget() {
        let io = StreamIo::new(config()).unwrap();
        let (mut device, worker) = io.split();
        device.input.try_push(&[1.0, 2.0]).unwrap();

        let stats = device.stats();
        assert_eq!(stats.queued_frames(config()), Some(2));
        assert_eq!(
            stats.estimated_queue_latency(config()),
            Duration::from_micros(125)
        );
        assert_eq!(worker.stats().input.queued_blocks, 1);
    }

    #[test]
    fn duplex_queue_capacities_are_independent() {
        let queues = StreamQueueConfig::new(4, 1);
        let io = StreamIo::new_with_queue_config(config(), queues).unwrap();
        assert_eq!(io.queue_config(), queues);
        let (device, worker) = io.split();
        assert_eq!(device.input.available_capacity(), 4);
        assert_eq!(worker.output.available_capacity(), 1);
    }

    #[test]
    fn queue_capacity_rejects_zero_sides() {
        assert!(matches!(
            StreamIo::new_with_queue_config(config(), StreamQueueConfig::new(0, 2)),
            Err(AudioError::InvalidConfig(_))
        ));
    }

    #[test]
    fn playback_priming_preserves_fifo_and_is_not_underflow() {
        let queues = StreamQueueConfig::new(2, 3).with_render_prefill(2);
        let io = StreamIo::new_with_queue_config(config(), queues).unwrap();
        assert_eq!(io.queue_config(), queues);
        let (mut device, mut worker) = io.split();
        let mut drainer = BlockDrainer::new(config()).unwrap();
        let mut output = [9.; 2];
        worker.output.try_push(&[1., 2.]).unwrap();
        assert_eq!(
            drainer
                .drain(&mut output, &mut device.output)
                .unwrap()
                .underflow_samples,
            0
        );
        assert_eq!(output, [0.; 2]);
        assert_eq!(device.output.stats().queued_blocks, 1);
        worker.output.try_push(&[3., 4.]).unwrap();
        drainer.drain(&mut output, &mut device.output).unwrap();
        assert_eq!(output, [1., 2.]);
        drainer.drain(&mut output, &mut device.output).unwrap();
        assert_eq!(output, [3., 4.]);
        assert_eq!(
            drainer
                .drain(&mut output, &mut device.output)
                .unwrap()
                .underflow_samples,
            2
        );
    }

    #[test]
    fn capture_loss_advances_sequence_but_aborted_reservation_does_not() {
        let (mut producer, mut consumer) = AudioRing::new(config().with_queue_blocks(1))
            .unwrap()
            .split();
        producer.try_push(&[1., 2.]).unwrap();
        assert!(matches!(
            producer.try_push(&[3., 4.]),
            Err(AudioError::QueueFull)
        ));
        assert_eq!(consumer.try_pop().unwrap().sequence, 0);
        drop(producer.try_acquire().unwrap());
        assert_eq!(producer.try_push(&[5., 6.]).unwrap(), 2);
        assert_eq!(consumer.try_pop().unwrap().sequence, 2);
    }

    #[test]
    fn model_batches_define_capacity_independently_of_device_period() {
        let stream = StreamConfig::default();
        let buffering = RealtimeBufferConfig::for_batch(stream, 12_000).unwrap();
        assert_eq!(stream.block_frames, 480);
        assert_eq!(buffering.queues.input_blocks, 52);
        assert_eq!(buffering.queues.output_blocks, 77);
        assert_eq!(buffering.queues.render_prefill_blocks, 38);
        assert!(
            StreamQueueConfig::new(1, 1)
                .with_render_prefill(2)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn host_callback_policy_trims_prefill_without_clock_drift_margin() {
        let stream = StreamConfig::default();
        let dual_clock = RealtimeBufferConfig::for_batch(stream, 12_000).unwrap();
        let host = RealtimeBufferConfig::for_host_callback(stream, 12_000, 960).unwrap();
        assert_eq!(host.batch_frames, 12_000);
        // The host now times the two margin blocks independently of ring depth.
        assert_eq!(host.queues.render_prefill_blocks, 25);
        assert!(host.queues.render_prefill_blocks < dual_clock.queues.render_prefill_blocks);
        assert_eq!(host.queues.input_blocks, 52);
        assert_eq!(host.queues.output_blocks, 54);

        let passthrough = RealtimeBufferConfig::for_host_callback(stream, 0, 0).unwrap();
        assert_eq!(passthrough.batch_frames, 0);
        assert_eq!(passthrough.queues.render_prefill_blocks, 1);
        assert!(passthrough.queues.output_blocks >= 3);

        assert!(matches!(
            RealtimeBufferConfig::for_host_callback(stream, usize::MAX, 480),
            Err(AudioError::InvalidConfig(_))
        ));
    }

    #[test]
    fn capture_assembler_accounts_for_every_lost_block_in_large_callback() {
        let config = config().with_queue_blocks(1);
        let (mut producer, mut consumer) = AudioRing::new(config).unwrap().split();
        let mut assembler = BlockAssembler::new(config).unwrap();
        assert!(matches!(
            assembler.push(&[1., 2., 3., 4., 5., 6., 7.], &mut producer),
            Err(AudioError::QueueFull)
        ));
        assert_eq!(assembler.dropped_blocks(), 2);
        assert_eq!(producer.stats().dropped_full, 2);
        assert_eq!(consumer.try_pop().unwrap().sequence, 0);
        assert_eq!(assembler.buffered_samples(), 1);
        assembler.push(&[8.], &mut producer).unwrap();
        let next = consumer.try_pop().unwrap();
        assert_eq!(next.sequence, 3);
        assert_eq!(next.samples, [7., 8.]);
    }

    #[test]
    fn playback_priming_does_not_hide_partial_interleaved_frames() {
        let config = StreamConfig {
            format: AudioFormat {
                sample_rate: 48_000,
                channels: 2,
            },
            block_frames: 2,
            queue_blocks: 2,
        };
        let (mut device, _) = StreamIo::new_with_queue_config(
            config,
            StreamQueueConfig::new(2, 2).with_render_prefill(2),
        )
        .unwrap()
        .split();
        let mut drainer = BlockDrainer::new(config).unwrap();
        assert!(matches!(
            drainer.drain_with_slip(&mut [0.; 3], &mut device.output, FrameSlip::Drop),
            Err(AudioError::PartialFrame)
        ));
    }

    #[test]
    fn latency_profile_tracks_callback_jitter_separately() {
        let stats = AudioLatencyStats::default();
        stats.record_callback_period(Duration::from_millis(10), Duration::from_millis(10));
        stats.record_callback_period(Duration::from_millis(12), Duration::from_millis(10));
        let snapshot = stats.snapshot();
        assert_eq!(snapshot.callback_periods, 2);
        assert_eq!(
            snapshot.callback_period_mean,
            Some(Duration::from_millis(11))
        );
        assert!(snapshot.callback_jitter_max >= Some(Duration::from_millis(2)));
        assert!(snapshot.callback_jitter_p95 >= Some(Duration::from_millis(2)));
        assert_eq!(snapshot.samples, 0);
    }

    #[test]
    fn opt_in_timestamps_survive_the_ring_boundary() {
        let clock = AudioClock::new();
        let timestamp = clock.now();
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        producer.try_push_at(&[1.0, 2.0], timestamp).unwrap();

        let lease = consumer.try_acquire().unwrap();
        assert_eq!(lease.timestamp(), timestamp);
        assert!(clock.elapsed(lease.timestamp()).is_some());
    }

    #[test]
    fn latency_stats_keep_last_and_maximum_age() {
        let stats = AudioLatencyStats::default();
        assert_eq!(stats.snapshot().samples, 0);
        stats.record(Duration::from_millis(3));
        stats.record(Duration::from_millis(7));
        let snapshot = stats.snapshot();
        assert_eq!(snapshot.samples, 2);
        assert_eq!(snapshot.last, Some(Duration::from_millis(7)));
        assert_eq!(snapshot.max, Some(Duration::from_millis(7)));
        assert_eq!(snapshot.mean, Some(Duration::from_millis(5)));
        assert!(snapshot.p50.unwrap() >= Duration::from_millis(3));
        assert!(snapshot.p95.unwrap() >= Duration::from_millis(7));
    }

    #[test]
    fn latency_stats_include_io_health_counters() {
        let stats = AudioLatencyStats::default();
        stats.record_underflow(4);
        stats.record_device_timestamp(true);
        stats.record_device_timestamp(false);
        stats.record_discontinuity();
        stats.record_queue_depth(3);
        stats.record_queue_depth(2);
        stats.record_queue_state(2, 4, 5, 1);
        stats.record_endpoint(480, 48_000);
        stats.record_endpoint_capacity_for(AudioDirection::Render, 960, 48_000);
        stats.record_stream_latency_for(AudioDirection::Render, 10_000);
        stats.record_wake_to_buffer_for(AudioDirection::Render, Duration::from_micros(80));
        let snapshot = stats.snapshot();
        assert_eq!(snapshot.underflow_samples, 4);
        assert_eq!(snapshot.timestamped_packets, 1);
        assert_eq!(snapshot.timestamp_errors, 1);
        assert_eq!(snapshot.discontinuities, 1);
        assert_eq!(snapshot.max_queue_blocks, 4);
        assert_eq!(snapshot.queue_overflows, 5);
        assert_eq!(snapshot.stale_drops, 1);
        assert_eq!(snapshot.max_endpoint_frames, 480);
        assert_eq!(
            snapshot.max_endpoint_latency,
            Some(Duration::from_millis(10))
        );
        assert_eq!(snapshot.endpoint_capacity_frames, 960);
        assert_eq!(
            snapshot.endpoint_capacity_latency,
            Some(Duration::from_millis(20))
        );
        assert_eq!(snapshot.render.endpoint_capacity_frames, 960);
        assert_eq!(
            snapshot.render.endpoint_capacity_latency,
            Some(Duration::from_millis(20))
        );
        assert_eq!(
            snapshot.render.stream_latency,
            Some(Duration::from_millis(1))
        );
        assert_eq!(snapshot.render.wake_to_buffer_samples, 1);
    }

    #[test]
    fn ring_preserves_sequence_and_bounds() {
        let mut ring = AudioRing::new(StreamConfig {
            queue_blocks: 1,
            ..config()
        })
        .unwrap();
        ring.push(&[0.0, 0.1]).unwrap();
        assert_eq!(
            ring.push(&[0.2, 0.3]).unwrap_err().to_string(),
            "audio queue is full"
        );
        assert_eq!(ring.pop().unwrap().sequence, 0);
        assert!(ring.is_empty());
    }

    #[test]
    fn split_ring_writes_without_allocating_queue_slots() {
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        producer
            .try_write_with(|slot| slot.copy_from_slice(&[1.0, 2.0]))
            .unwrap();
        let mut block = [0.0; 2];
        let sequence = consumer.try_copy_into(&mut block).unwrap();
        assert_eq!(sequence, 0);
        assert_eq!(block, [1.0, 2.0]);
        assert_eq!(producer.stats().high_water_blocks, 1);
    }

    #[test]
    fn worker_wait_times_out_when_input_is_empty() {
        let (_, consumer) = AudioRing::new(config()).unwrap().split();
        assert!(!consumer.wait_for_data(Some(Duration::ZERO)));
    }

    #[test]
    fn producer_wakes_a_waiting_worker_without_losing_the_publish() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let (mut producer, consumer) = AudioRing::new(config()).unwrap().split();
        let barrier = Arc::new(Barrier::new(2));
        let worker_barrier = Arc::clone(&barrier);
        let worker = thread::spawn(move || {
            worker_barrier.wait();
            consumer.wait_for_data(Some(Duration::from_secs(1)))
        });
        barrier.wait();
        producer.try_push(&[9.0, 10.0]).unwrap();
        assert!(worker.join().unwrap());
    }

    #[test]
    fn leases_expose_slots_without_queue_copies() {
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        let mut write = producer.try_acquire().unwrap();
        write.samples_mut().copy_from_slice(&[3.0, 4.0]);
        assert_eq!(write.commit(), 0);

        let read = consumer.try_acquire().unwrap();
        assert_eq!(read.sequence(), 0);
        assert_eq!(read.samples(), &[3.0, 4.0]);
        drop(read);
        assert_eq!(producer.available_capacity(), config().queue_blocks);
    }

    #[test]
    fn dropped_write_lease_does_not_publish_partial_audio() {
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        {
            let mut lease = producer.try_acquire().unwrap();
            lease.samples_mut().fill(99.0);
        }
        assert!(consumer.try_acquire().is_err());

        producer.try_push(&[5.0, 6.0]).unwrap();
        assert_eq!(consumer.try_pop().unwrap().samples, vec![5.0, 6.0]);
    }

    #[test]
    fn worker_can_hold_input_and_output_leases_together() {
        let io = StreamIo::new(config()).unwrap();
        let (mut device, mut worker) = io.split();
        let clock = AudioClock::new();
        let captured_at = clock.now();
        device.input.try_push_at(&[7.0, 8.0], captured_at).unwrap();

        let (input, mut output) = worker.try_input_output().unwrap();
        output.samples_mut().copy_from_slice(input.samples());
        output.set_timestamp(input.timestamp());
        output.commit();
        drop(input);

        let output_lease = device.output.try_acquire().unwrap();
        assert_eq!(output_lease.timestamp(), captured_at);
        assert_eq!(output_lease.samples(), &[7.0, 8.0]);
    }

    #[test]
    fn output_wait_wakes_after_render_releases_full_queue() {
        let io = StreamIo::new(config().with_queue_blocks(1)).unwrap();
        let (mut device, mut worker) = io.split();
        worker.output.try_push(&[1.0, 2.0]).unwrap();
        assert!(!worker.output.wait_for_capacity(Some(Duration::ZERO)));
        drop(device.output.try_acquire().unwrap());
        assert!(
            worker
                .output
                .wait_for_capacity(Some(Duration::from_millis(1)))
        );
    }

    #[test]
    fn paired_acquire_does_not_consume_input_when_output_is_full() {
        let config = config();
        let io = StreamIo::new_with_queue_config(config, StreamQueueConfig::new(2, 1)).unwrap();
        let (mut device, mut worker) = io.split();
        device.input.try_push(&[1.0, 2.0]).unwrap();
        worker.output.try_push(&[9.0, 9.0]).unwrap();

        assert!(matches!(
            worker.try_input_output(),
            Err(AudioError::QueueFull)
        ));
        assert_eq!(worker.input.len(), 1);
        assert_eq!(worker.input.try_pop().unwrap().samples, vec![1.0, 2.0]);
    }

    #[test]
    fn drainer_reports_source_timestamp_for_profiled_audio() {
        let clock = AudioClock::new();
        let timestamp = clock.now();
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        producer.try_push_at(&[1.0, 2.0], timestamp).unwrap();

        let mut drainer = BlockDrainer::new(config()).unwrap();
        let mut output = [0.0; 2];
        let report = drainer.drain(&mut output, &mut consumer).unwrap();
        assert_eq!(report.source_timestamp, timestamp);
    }

    #[test]
    fn assembler_and_drainer_handle_non_matching_callback_sizes() {
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        let mut assembler = BlockAssembler::new(config()).unwrap();
        assert_eq!(assembler.push(&[1.0], &mut producer).unwrap(), 0);
        assert_eq!(assembler.push(&[2.0, 3.0, 4.0], &mut producer).unwrap(), 2);

        let mut drainer = BlockDrainer::new(config()).unwrap();
        let mut output = [0.0; 3];
        let report = drainer.drain(&mut output, &mut consumer).unwrap();
        assert_eq!(output, [1.0, 2.0, 3.0]);
        assert_eq!(report.blocks_consumed, 2);
        assert_eq!(report.underflow_samples, 0);
    }

    #[test]
    fn assembler_reset_drops_partial_block_at_discontinuity() {
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        let mut assembler = BlockAssembler::new(config()).unwrap();
        assert_eq!(assembler.push(&[1.0], &mut producer).unwrap(), 0);
        assembler.reset();
        assert_eq!(assembler.push(&[2.0, 3.0], &mut producer).unwrap(), 1);
        let mut block = [0.0; 2];
        consumer.try_copy_into(&mut block).unwrap();
        assert_eq!(block, [2.0, 3.0]);
    }

    #[test]
    fn latest_copy_drops_stale_blocks() {
        let (mut producer, mut consumer) = AudioRing::new(config()).unwrap().split();
        producer.try_push(&[1.0, 1.0]).unwrap();
        producer.try_push(&[2.0, 2.0]).unwrap();
        let mut latest = [0.0; 2];
        consumer.try_copy_latest_into(&mut latest).unwrap();
        assert_eq!(latest, [2.0, 2.0]);
        assert!(consumer.is_empty());
        assert_eq!(consumer.stats().dropped_stale, 1);
    }

    #[test]
    fn worker_latest_input_discards_old_blocks_before_borrowing() {
        let io = StreamIo::new(config()).unwrap();
        let (mut device, mut worker) = io.split();
        device.input.try_push(&[1.0, 1.0]).unwrap();
        device.input.try_push(&[2.0, 2.0]).unwrap();
        let input = worker.wait_latest_input(Some(Duration::ZERO)).unwrap();
        assert_eq!(input.samples(), &[2.0, 2.0]);
        drop(input);
        assert_eq!(worker.stats().input.dropped_stale, 1);
    }

    #[test]
    fn worker_process_once_waits_and_commits_without_staging() {
        let io = StreamIo::new(config()).unwrap();
        let (mut device, mut worker) = io.split();
        device.input.try_push(&[1.0, 2.0]).unwrap();
        worker
            .process_once(
                WorkerSchedule {
                    input_policy: WorkerInputPolicy::Fifo,
                    timeout: Some(Duration::ZERO),
                },
                |input, output| {
                    output.copy_from_slice(input);
                    Ok(())
                },
            )
            .unwrap();
        let mut rendered = [0.0; 2];
        device.output.try_copy_into(&mut rendered).unwrap();
        assert_eq!(rendered, [1.0, 2.0]);
    }

    #[test]
    fn worker_timeout_is_distinct_from_queue_state() {
        let io = StreamIo::new(config()).unwrap();
        let (_, mut worker) = io.split();
        assert!(matches!(
            worker.wait_input(Some(Duration::ZERO)),
            Err(AudioError::Timeout)
        ));
    }

    #[test]
    fn directional_profile_exposes_queue_and_clock_trends() {
        let stats = AudioLatencyStats::default();
        stats.record_callback_period_for(
            AudioDirection::Render,
            Duration::from_millis(10),
            Duration::from_millis(10),
        );
        stats.record_queue_state_for(AudioDirection::Render, 1, 2, 3, 4);
        stats.record_endpoint_for(AudioDirection::Render, 480, 48_000);
        stats.record_device_clock(AudioDirection::Render, 0, 1_000_000, 48_000);
        stats.record_device_clock(AudioDirection::Render, 48_000, 11_000_000, 48_000);
        let snapshot = stats.snapshot();
        assert_eq!(snapshot.render.callback_periods, 1);
        assert_eq!(snapshot.render.max_queue_blocks, 2);
        assert_eq!(snapshot.render.queue_overflows, 3);
        assert_eq!(snapshot.render.stale_drops, 4);
        assert_eq!(snapshot.render.max_endpoint_frames, 480);
        assert_eq!(snapshot.render.clock_samples, 2);
        assert_eq!(snapshot.render.clock_drift_ppm, Some(0));
    }

    #[test]
    fn device_clock_reset_reanchors_drift_measurement() {
        let stats = AudioLatencyStats::default();
        let direction = AudioDirection::Render;
        stats.record_device_clock(direction, 48_000, 12_000_000, 48_000);
        stats.record_device_clock(direction, 96_004, 22_000_000, 48_000);
        assert!(stats.snapshot().render.clock_drift_ppm.unwrap() > 0);
        stats.record_device_clock(direction, 0, 23_000_000, 48_000);
        assert_eq!(stats.snapshot().render.clock_drift_ppm, None);
        stats.record_device_clock(direction, 48_000, 33_000_000, 48_000);
        assert_eq!(stats.snapshot().render.clock_drift_ppm, Some(0));
    }

    #[test]
    fn partial_block_timestamp_tracks_first_frame_after_slip() {
        for slip in [FrameSlip::None, FrameSlip::Drop, FrameSlip::Duplicate] {
            let config = StreamConfig {
                block_frames: 4,
                ..config()
            };
            let (mut producer, mut consumer) = AudioRing::new(config).unwrap().split();
            let stamp = AudioClock::new().now();
            producer.try_push_at(&[1.; 4], stamp).unwrap();
            let mut drainer = BlockDrainer::new(config).unwrap();
            drainer.drain(&mut [0.; 1], &mut consumer).unwrap();
            let report = drainer
                .drain_with_slip(&mut [0.; 2], &mut consumer, slip)
                .unwrap();
            assert_eq!(
                report.source_timestamp,
                stamp.later_by(Duration::from_nanos(62_500))
            );
        }
    }

    #[test]
    fn full_reservation_does_not_count_as_dropped_audio() {
        let (mut producer, mut consumer) = AudioRing::new(config().with_queue_blocks(1))
            .unwrap()
            .split();
        producer.try_push(&[0.; 2]).unwrap();
        assert!(matches!(producer.try_acquire(), Err(AudioError::QueueFull)));
        assert_eq!(producer.stats().dropped_full, 0);
        consumer.try_pop().unwrap();
        assert_eq!(producer.try_push(&[1.; 2]).unwrap(), 1);
    }

    #[test]
    fn frame_slip_correction_is_bounded_to_one_source_frame() {
        let mut ring = AudioRing::new(StreamConfig {
            block_frames: 2,
            queue_blocks: 4,
            ..config()
        })
        .unwrap();
        ring.push(&[1.0, 2.0]).unwrap();
        ring.push(&[3.0, 4.0]).unwrap();
        ring.push(&[5.0, 6.0]).unwrap();
        let (producer, mut consumer) = ring.split();
        drop(producer);
        let mut drainer = BlockDrainer::new(StreamConfig {
            block_frames: 2,
            queue_blocks: 4,
            ..config()
        })
        .unwrap();
        let mut output = [0.0; 4];
        drainer
            .drain_with_slip(&mut output, &mut consumer, FrameSlip::Drop)
            .unwrap();
        assert_eq!(output, [1.0, 2.0, 4.0, 5.0]);

        let mut ring = AudioRing::new(StreamConfig {
            block_frames: 2,
            queue_blocks: 4,
            ..config()
        })
        .unwrap();
        ring.push(&[1.0, 2.0]).unwrap();
        ring.push(&[3.0, 4.0]).unwrap();
        let (_, mut consumer) = ring.split();
        let mut drainer = BlockDrainer::new(StreamConfig {
            block_frames: 2,
            queue_blocks: 4,
            ..config()
        })
        .unwrap();
        drainer
            .drain_with_slip(&mut output, &mut consumer, FrameSlip::Duplicate)
            .unwrap();
        assert_eq!(output, [1.0, 2.0, 3.0, 3.0]);
    }

    #[test]
    fn two_frame_drop_refills_or_silences_the_last_frame() {
        for replacement in [false, true] {
            let config = StreamConfig {
                block_frames: 2,
                queue_blocks: 2,
                ..config()
            };
            let mut ring = AudioRing::new(config).unwrap();
            ring.push(&[1.0, 2.0]).unwrap();
            if replacement {
                ring.push(&[3.0, 4.0]).unwrap();
            }
            let (_, mut consumer) = ring.split();
            let mut drainer = BlockDrainer::new(config).unwrap();
            let mut output = [99.0; 2];
            let report = drainer
                .drain_with_slip(&mut output, &mut consumer, FrameSlip::Drop)
                .unwrap();
            assert_eq!(output, [1.0, if replacement { 3.0 } else { 0.0 }]);
            assert_eq!(report.underflow_samples, usize::from(!replacement));
        }
    }

    #[test]
    fn frame_drop_clears_tail_when_no_replacement_frame_exists() {
        let mut ring = AudioRing::new(StreamConfig {
            block_frames: 2,
            queue_blocks: 1,
            ..config()
        })
        .unwrap();
        ring.push(&[1.0, 2.0]).unwrap();
        let (_, mut consumer) = ring.split();
        let mut drainer = BlockDrainer::new(StreamConfig {
            block_frames: 2,
            queue_blocks: 1,
            ..config()
        })
        .unwrap();
        let mut output = [99.0; 4];
        let report = drainer
            .drain_with_slip(&mut output, &mut consumer, FrameSlip::Drop)
            .unwrap();
        assert_eq!(output, [1.0, 2.0, 0.0, 0.0]);
        assert_eq!(report.underflow_samples, 2);
    }

    #[test]
    fn optional_underflow_fade_smooths_entry_recovery_and_frame_slip() {
        let cfg = StreamConfig {
            format: AudioFormat {
                sample_rate: 48_000,
                channels: 2,
            },
            block_frames: 4,
            queue_blocks: 4,
        };
        let ring = AudioRing::new(cfg).unwrap();
        let (mut producer, mut consumer) = ring.split();
        let mut drainer = BlockDrainer::new(cfg)
            .unwrap()
            .with_underflow_fade_frames(3);

        // 1. Steady audio establishes per-channel last_frame = [0.8, -0.4].
        producer
            .try_push(&[0.8, -0.4, 0.8, -0.4, 0.8, -0.4, 0.8, -0.4])
            .unwrap();
        let mut out = [0.0; 8];
        let r1 = drainer.drain(&mut out, &mut consumer).unwrap();
        assert_eq!(r1.underflow_samples, 0);
        assert_eq!(out, [0.8, -0.4, 0.8, -0.4, 0.8, -0.4, 0.8, -0.4]);

        // 2. Underflow split across two short 2-frame callbacks smoothly decays
        // [0.75, 0.5, 0.25, 0.0] while still reporting exact underflow_samples.
        let mut drop_a = [9.0; 4];
        let r2 = drainer.drain(&mut drop_a, &mut consumer).unwrap();
        assert_eq!(r2.underflow_samples, 4);
        assert!((drop_a[0] - 0.6).abs() < 1e-5);
        assert!((drop_a[1] - (-0.3)).abs() < 1e-5);
        assert!((drop_a[2] - 0.4).abs() < 1e-5);
        assert!((drop_a[3] - (-0.2)).abs() < 1e-5);

        let mut drop_b = [9.0; 4];
        let r3 = drainer.drain(&mut drop_b, &mut consumer).unwrap();
        assert_eq!(r3.underflow_samples, 4);
        assert!((drop_b[0] - 0.2).abs() < 1e-5);
        assert!((drop_b[1] - (-0.1)).abs() < 1e-5);
        assert_eq!(drop_b[2], 0.0);
        assert_eq!(drop_b[3], 0.0);

        // 3. Recovery ramps smoothly back up [0.25, 0.5, 0.75, 1.0].
        producer
            .try_push(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
            .unwrap();
        let mut rec = [0.0; 8];
        let r4 = drainer.drain(&mut rec, &mut consumer).unwrap();
        assert_eq!(r4.underflow_samples, 0);
        assert!((rec[0] - 0.25).abs() < 1e-5);
        assert!((rec[1] - (-0.25)).abs() < 1e-5);
        assert!((rec[2] - 0.5).abs() < 1e-5);
        assert!((rec[4] - 0.75).abs() < 1e-5);
        assert!((rec[6] - 1.0).abs() < 1e-5);

        // 4. FrameSlip::Drop underflow also applies smooth fade-out.
        let mut slip_out = [9.0; 8];
        let r5 = drainer
            .drain_with_slip(&mut slip_out, &mut consumer, FrameSlip::Drop)
            .unwrap();
        assert_eq!(r5.underflow_samples, 8);
        assert!((slip_out[0] - 0.75).abs() < 1e-5);
        assert!((slip_out[2] - 0.5).abs() < 1e-5);
        assert!((slip_out[4] - 0.25).abs() < 1e-5);
        assert_eq!(slip_out[6], 0.0);

        // 5. Short 1-frame underflow (incomplete fade-out) crossfades smoothly
        // from the remaining tail instead of dropping abruptly back to near-zero.
        drainer.reset();
        producer
            .try_push(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
            .unwrap();
        let mut unity = [0.0; 8];
        drainer.drain(&mut unity, &mut consumer).unwrap();
        let mut one_frame_gap = [0.0; 2];
        let rgap = drainer.drain(&mut one_frame_gap, &mut consumer).unwrap();
        assert_eq!(rgap.underflow_samples, 2);
        assert!((one_frame_gap[0] - 0.75).abs() < 1e-5);
        assert!((one_frame_gap[1] - (-0.75)).abs() < 1e-5);

        producer
            .try_push(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
            .unwrap();
        let mut short_rec = [0.0; 8];
        drainer.drain(&mut short_rec, &mut consumer).unwrap();
        // Recovery interpolates 0.75 -> 1.0 (0.8125, 0.875, 0.9375, 1.0), never dropping to 0.25.
        assert!((short_rec[0] - 0.8125).abs() < 1e-5);
        assert!((short_rec[1] - (-0.8125)).abs() < 1e-5);
        assert!((short_rec[2] - 0.875).abs() < 1e-5);
        assert!((short_rec[4] - 0.9375).abs() < 1e-5);
        assert!((short_rec[6] - 1.0).abs() < 1e-5);

        // 6. Explicit reset clears recovery ramp so fresh audio starts at unity.
        drainer.reset();
        producer
            .try_push(&[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
            .unwrap();
        let mut after_reset = [0.0; 8];
        drainer.drain(&mut after_reset, &mut consumer).unwrap();
        assert_eq!(after_reset, [0.5; 8]);
    }
}
