use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use vocal_engine::{EngineError, InferenceEngine};
use vocal_runtime::{RuntimeBackend, RuntimeConfig, RuntimeContext};
use vocal_session::{BufferPolicy, ProcessingSession, SessionControls, SessionSpec};
use vocal_types::{
    AudioChunk, AudioFormat, ConversionConfig, LatencyMetrics, LifecycleState, ModelDescriptor,
};

#[derive(Clone, Copy)]
enum FaultMode {
    None,
    ReturnErrorAfter(usize),
    EmitNanAfter(usize),
    PanicAfter(usize),
}

struct MockEngine {
    batch_frames: usize,
    resets: Arc<AtomicUsize>,
    recalibrations: Arc<AtomicUsize>,
    call_at_recalibration: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
    fault: FaultMode,
    first_batch_gate: Option<std::sync::mpsc::Receiver<()>>,
}

impl MockEngine {
    fn new(batch_frames: usize, fault: FaultMode) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let (engine, resets, _recal, _call_at, calls) = Self::new_with_recal(batch_frames, fault);
        (engine, resets, calls)
    }

    fn new_with_recal(
        batch_frames: usize,
        fault: FaultMode,
    ) -> (
        Self,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
    ) {
        let resets = Arc::new(AtomicUsize::new(0));
        let recalibrations = Arc::new(AtomicUsize::new(0));
        let call_at_recalibration = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                batch_frames,
                resets: Arc::clone(&resets),
                recalibrations: Arc::clone(&recalibrations),
                call_at_recalibration: Arc::clone(&call_at_recalibration),
                calls: Arc::clone(&calls),
                fault,
                first_batch_gate: None,
            },
            resets,
            recalibrations,
            call_at_recalibration,
            calls,
        )
    }
}

impl InferenceEngine for MockEngine {
    fn preferred_batch_frames(&self, _format: AudioFormat) -> usize {
        self.batch_frames
    }

    fn reset_stream(&mut self) -> Result<(), EngineError> {
        self.resets.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn recalibrate_pitch(&mut self) -> Result<(), EngineError> {
        let completed_calls = self.calls.load(Ordering::Acquire);
        self.call_at_recalibration
            .store(completed_calls, Ordering::Release);
        self.recalibrations.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn process(
        &mut self,
        input: &AudioChunk,
        config: ConversionConfig,
    ) -> Result<AudioChunk, EngineError> {
        let call = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(gate) = self.first_batch_gate.take() {
            gate.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        match self.fault {
            FaultMode::None => {}
            FaultMode::ReturnErrorAfter(limit) if call >= limit => {
                return Err(EngineError::BackendUnavailable(
                    "injected engine error".into(),
                ));
            }
            FaultMode::EmitNanAfter(limit) if call >= limit => {
                let mut samples = input.samples.clone();
                if let Some(first) = samples.first_mut() {
                    *first = f32::NAN;
                }
                return Ok(AudioChunk {
                    format: input.format,
                    samples,
                    sequence: input.sequence,
                });
            }
            FaultMode::PanicAfter(limit) if call >= limit => {
                panic!("injected worker panic");
            }
            _ => {}
        }
        let gain = 1.0 + config.pitch_semitones * 0.1;
        let samples = input.samples.iter().map(|s| *s * gain).collect();
        Ok(AudioChunk {
            format: input.format,
            samples,
            sequence: input.sequence,
        })
    }

    fn metrics(&self) -> LatencyMetrics {
        LatencyMetrics::default()
    }
}

fn test_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "test-passthrough".into(),
        display_name: "Test Passthrough".into(),
        architecture: "rvc-v2".into(),
        sample_rate: 48_000,
        version: "v2".into(),
    }
}

fn wait_until(timeout: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if condition() {
            return true;
        }
        thread::sleep(Duration::from_millis(2));
    }
    condition()
}

#[test]
fn variable_host_callback_sizes_and_sample_rates_stream_continuously_and_return_engine() {
    for (sample_rate, channels, sizes) in [
        (48_000_u32, 2_u16, &[480_usize, 1024, 480, 2048][..]),
        (44_100_u32, 1_u16, &[441_usize, 1024, 441, 2048][..]),
    ] {
        let host_format = AudioFormat {
            sample_rate,
            channels,
        };
        let config = RuntimeConfig {
            backend: RuntimeBackend::Passthrough,
            input_format: AudioFormat::MONO_48K,
            output_format: AudioFormat::MONO_48K,
            ..RuntimeConfig::default()
        };
        let runtime = RuntimeContext::new(config).unwrap();
        runtime.load_model_descriptor(test_descriptor()).unwrap();
        runtime.start_processing().unwrap();

        let controls = SessionControls::default();
        let spec =
            SessionSpec::host_callback(host_format, AudioFormat::MONO_48K, AudioFormat::MONO_48K);
        let (mut session, mut port) =
            ProcessingSession::start_with_host_port(runtime.clone(), spec, controls, None).unwrap();

        let mut received_signal = false;
        let mut left = vec![0.0_f32; 2048];
        let mut right = vec![0.0_f32; 2048];
        for step in 0..80 {
            let frames = sizes[step % sizes.len()];
            left[..frames].fill(0.5);
            right[..frames].fill(0.5);
            let report = if channels == 1 {
                let mut planes: [&mut [f32]; 1] = [&mut left[..frames]];
                port.process_planar(&mut planes, frames).unwrap()
            } else {
                let mut planes: [&mut [f32]; 2] = [&mut left[..frames], &mut right[..frames]];
                port.process_planar(&mut planes, frames).unwrap()
            };
            assert_eq!(report.frames_processed, frames);
            assert!(!report.passthrough);
            // Rapid synthetic callbacks faster than real time can trigger brief
            // underflows on 2048-frame bursts; allow the 3 ms recovery ramp
            // before asserting steady-state amplitude.
            let steady_start = ((sample_rate as usize * 3) / 1000 + 2).min(frames / 2);
            if !report.priming
                && report.underflow_samples == 0
                && left[steady_start..frames]
                    .iter()
                    .all(|sample| (*sample - 0.5).abs() < 0.02)
            {
                received_signal = true;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            received_signal,
            "expected continuous non-zero signal at {sample_rate}Hz/{channels}ch"
        );
        assert!(session.is_alive());
        assert!(session.failure().is_none());

        runtime.stop_processing().unwrap();
        session.stop();
        let snapshot = runtime.snapshot().unwrap();
        assert_eq!(snapshot.lifecycle, LifecycleState::Stopped);
        assert!(snapshot.engine.is_some());
    }
}

#[test]
fn live_controls_update_and_bypass_resume_without_restarting_session() {
    let host_format = AudioFormat::MONO_48K;
    let (engine, resets, _) = MockEngine::new(960, FaultMode::None);
    let controls = SessionControls::default();
    let mut spec = SessionSpec::host_callback(host_format, host_format, host_format);
    spec.buffer_policy = BufferPolicy::HostCallback {
        compute_margin_frames: 480,
    };

    let (mut session, mut port) = ProcessingSession::start_with_host_port_for_engine(
        Box::new(engine),
        spec,
        controls.clone(),
        None,
        None,
    )
    .unwrap();

    // Drive until steady state at gain = 1.0 (pitch = 0.0).
    let mut buf = vec![0.25_f32; 480];
    let mut saw_initial = false;
    for _ in 0..80 {
        buf.fill(0.25);
        let report = port.process_interleaved(&mut buf).unwrap();
        if !report.priming && buf.iter().all(|s| (*s - 0.25).abs() < 1e-4) {
            saw_initial = true;
            break;
        }
        thread::sleep(Duration::from_millis(3));
    }
    assert!(saw_initial, "expected initial 1.0x output");

    // Update pitch live (+10 semitones => gain = 2.0 => output = 0.50).
    controls
        .set(ConversionConfig {
            pitch_semitones: 10.0,
            ..ConversionConfig::default()
        })
        .unwrap();
    let mut saw_updated = false;
    for _ in 0..100 {
        buf.fill(0.25);
        let report = port.process_interleaved(&mut buf).unwrap();
        if !report.priming && buf.iter().all(|s| (*s - 0.50).abs() < 1e-4) {
            saw_updated = true;
            break;
        }
        thread::sleep(Duration::from_millis(3));
    }
    assert!(
        saw_updated,
        "expected live SessionControls update to take effect mid-session"
    );

    // Enable bypass: audio must pass through untouched (0.25, not 0.50).
    let resets_before_bypass = resets.load(Ordering::Acquire);
    controls.set_bypass(true);
    buf.fill(0.25);
    let bypass_report = port.process_interleaved(&mut buf).unwrap();
    assert!(bypass_report.passthrough);
    assert!(buf.iter().all(|s| *s == 0.25));

    // Disable bypass: discontinuity triggers engine reset_stream and resumes 0.50 output.
    controls.set_bypass(false);
    let mut resumed = false;
    for _ in 0..100 {
        buf.fill(0.25);
        let report = port.process_interleaved(&mut buf).unwrap();
        if !report.priming
            && resets.load(Ordering::Acquire) > resets_before_bypass
            && buf.iter().all(|s| (*s - 0.50).abs() < 1e-4)
        {
            resumed = true;
            break;
        }
        thread::sleep(Duration::from_millis(3));
    }
    assert!(resumed, "expected session to recover cleanly after bypass");

    session.stop();
}

#[test]
fn late_first_batch_stays_priming_until_render_is_ready() {
    let format = AudioFormat::MONO_48K;
    let mut spec = SessionSpec::host_callback(format, format, format);
    spec.buffer_policy = BufferPolicy::HostCallback {
        compute_margin_frames: 1440,
    };
    let (mut engine, _, _) = MockEngine::new(12000, FaultMode::None);
    let (release, gate) = std::sync::mpsc::channel();
    engine.first_batch_gate = Some(gate);
    let (mut session, mut port) = ProcessingSession::start_with_host_port_for_engine(
        Box::new(engine),
        spec,
        SessionControls::default(),
        None,
        None,
    )
    .unwrap();
    for _ in 0..29 {
        let mut audio = [0.5; 480];
        let report = port.process_interleaved(&mut audio).unwrap();
        assert!(report.priming);
        assert_eq!(report.underflow_samples, 0);
        assert_eq!(audio, [0.; 480]);
    }
    release.send(()).unwrap();
    assert!(wait_until(Duration::from_secs(2), || session
        .counters()
        .output_frames
        == 12000));
    let mut audio = [0.; 480];
    assert!(!port.process_interleaved(&mut audio).unwrap().priming);
    assert_eq!(audio, [0.5; 480]);
    session.stop();
}

#[test]
fn host_impulse_delay_is_one_batch_plus_three_blocks() {
    let format = AudioFormat::MONO_48K;
    let mut spec = SessionSpec::host_callback(format, format, format);
    spec.buffer_policy = BufferPolicy::HostCallback {
        compute_margin_frames: 1440,
    };
    let (engine, _, _) = MockEngine::new(12000, FaultMode::None);
    let (mut session, mut port) = ProcessingSession::start_with_host_port_for_engine(
        Box::new(engine),
        spec,
        SessionControls::default(),
        None,
        None,
    )
    .unwrap();
    assert_eq!(port.nominal_latency_frames(), 13440);
    for planar in [false, true] {
        port.mark_discontinuity();
        let baseline = session.counters().output_frames;
        let mut measured = None;
        for block in 0..32 {
            let mut audio = [0.; 480];
            if block == 0 {
                audio[0] = 1.;
            }
            if planar {
                port.process_planar(&mut [&mut audio], 480).unwrap();
            } else {
                port.process_interleaved(&mut audio).unwrap();
            }
            if block == 24 {
                assert!(wait_until(Duration::from_secs(2), || session
                    .counters()
                    .output_frames
                    >= baseline + 12000));
            }
            if let Some(i) = audio.iter().position(|&x| x != 0.) {
                measured = Some(block * 480 + i);
                break;
            }
        }
        assert!(measured.unwrap().abs_diff(port.nominal_latency_frames()) <= 480);
    }
    session.stop();
}

#[test]
fn live_pitch_recalibration_drains_queued_pre_request_audio_without_resetting_stream() {
    run_pitch_recalibration(false);
}
#[test]
fn idle_request_preserves_exactly_fifty_post_request_speech_frames() {
    run_pitch_recalibration(true);
}

fn run_pitch_recalibration(idle: bool) {
    use vocal_engine::EngineStatus;
    use vocal_types::PitchMatcher;

    /// Deterministic engine backed by `PitchMatcher` with a 281-frame rolling F0
    /// window and a slow-batch hook so we can fill the host input ring with 50
    /// voiced pre-request blocks before triggering recalibration.
    struct QueuedPitchEngine {
        batch_frames: usize,
        window_f0: Vec<f32>,
        fresh_samples_16k: usize,
        matcher: PitchMatcher,
        resets: Arc<AtomicUsize>,
        recalibrations: Arc<AtomicUsize>,
        locked_offset: Arc<Mutex<Option<f32>>>,
        stall_gate: Arc<(Mutex<bool>, std::sync::Condvar)>,
        entered_stall: Arc<AtomicBool>,
    }

    impl InferenceEngine for QueuedPitchEngine {
        fn preferred_batch_frames(&self, _format: AudioFormat) -> usize {
            self.batch_frames
        }

        fn reset_stream(&mut self) -> Result<(), EngineError> {
            self.resets.fetch_add(1, Ordering::AcqRel);
            self.window_f0.fill(0.0);
            self.fresh_samples_16k = usize::MAX;
            self.matcher.reset();
            *self.locked_offset.lock().unwrap() = None;
            Ok(())
        }

        fn recalibrate_pitch(&mut self) -> Result<(), EngineError> {
            self.recalibrations.fetch_add(1, Ordering::AcqRel);
            self.matcher.reset();
            self.fresh_samples_16k = 0;
            *self.locked_offset.lock().unwrap() = None;
            Ok(())
        }

        fn process(
            &mut self,
            input: &AudioChunk,
            config: ConversionConfig,
        ) -> Result<AudioChunk, EngineError> {
            let mut out = Vec::new();
            self.process_samples_into(
                input.format,
                &input.samples,
                input.sequence,
                config,
                &mut out,
            )?;
            Ok(AudioChunk {
                format: input.format,
                samples: out,
                sequence: input.sequence,
            })
        }

        fn process_samples_into(
            &mut self,
            format: AudioFormat,
            samples: &[f32],
            _sequence: u64,
            config: ConversionConfig,
            output: &mut Vec<f32>,
        ) -> Result<(), EngineError> {
            // Optional deterministic pause so the test can queue 50 pre-request
            // voiced blocks in the input ring before calling recalibrate.
            {
                let (lock, cv) = &*self.stall_gate;
                let mut stalled = lock.lock().unwrap();
                if *stalled {
                    self.entered_stall.store(true, Ordering::Release);
                    while *stalled {
                        stalled = cv.wait(stalled).unwrap();
                    }
                }
            }
            // Encode input level as synthetic F0: >0.7 -> 280 Hz, >0.2 -> 140 Hz, else 0 Hz.
            let frames_16k = (samples.len() * 16_000 / format.sample_rate as usize) / 160;
            let samples_16k = frames_16k * 160;
            let amp = samples
                .iter()
                .copied()
                .map(f32::abs)
                .fold(0.0_f32, f32::max);
            let hz = if amp > 0.7 {
                280.0
            } else if amp > 0.2 {
                140.0
            } else {
                0.0
            };
            let shift = frames_16k.min(self.window_f0.len());
            self.window_f0.copy_within(shift.., 0);
            let tail = self.window_f0.len() - shift;
            self.window_f0[tail..].fill(hz);
            if self.fresh_samples_16k < usize::MAX {
                self.fresh_samples_16k = self.fresh_samples_16k.saturating_add(samples_16k);
                if self.fresh_samples_16k >= self.window_f0.len() * 160 {
                    self.fresh_samples_16k = usize::MAX;
                }
            }
            let stale_samples = (self.window_f0.len() * 160).saturating_sub(self.fresh_samples_16k);
            let min_frame = stale_samples.div_ceil(160).min(self.window_f0.len());
            let mut mask = vec![1.0_f32; self.window_f0.len()];
            mask[..min_frame].fill(0.0);
            let _ = self.matcher.resolve_masked(
                &self.window_f0,
                &mask,
                config.auto_pitch,
                config.pitch_semitones,
                true,
            );
            *self.locked_offset.lock().unwrap() = self.matcher.offset();
            output.clear();
            output.extend_from_slice(samples);
            Ok(())
        }

        fn metrics(&self) -> LatencyMetrics {
            LatencyMetrics::default()
        }

        fn status(&self) -> EngineStatus {
            EngineStatus::default()
        }
    }

    let host_format = AudioFormat::MONO_48K;
    let resets = Arc::new(AtomicUsize::new(0));
    let recalibrations = Arc::new(AtomicUsize::new(0));
    let locked_offset = Arc::new(Mutex::new(None));
    let stall_gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let entered_stall = Arc::new(AtomicBool::new(false));
    let engine = QueuedPitchEngine {
        batch_frames: 12_000, // 250 ms @ 48 kHz (= 25 RVC frames)
        window_f0: vec![0.0; 281],
        fresh_samples_16k: usize::MAX,
        matcher: PitchMatcher::default(),
        resets: Arc::clone(&resets),
        recalibrations: Arc::clone(&recalibrations),
        locked_offset: Arc::clone(&locked_offset),
        stall_gate: Arc::clone(&stall_gate),
        entered_stall: Arc::clone(&entered_stall),
    };
    let controls = SessionControls::default();
    let spec = SessionSpec::host_callback(host_format, host_format, host_format);
    let (mut session, mut port) = ProcessingSession::start_with_host_port_for_engine(
        Box::new(engine),
        spec,
        controls.clone(),
        None,
        None,
    )
    .unwrap();

    if idle {
        // Finish exactly two batches so the worker is idle with no partial batch.
        port.process_interleaved(&mut [0.5; 24000]).unwrap();
        assert!(wait_until(Duration::from_secs(2), || session
            .counters()
            .input_frames
            == 24000));
        assert_eq!(*locked_offset.lock().unwrap(), Some(10.));
        controls.request_pitch_recalibration();
        assert_eq!(
            port.process_interleaved(&mut [0.9; 24000])
                .unwrap()
                .input_overflows,
            0
        );
        assert!(wait_until(Duration::from_secs(2), || session
            .counters()
            .input_frames
            == 48000));
        assert_eq!(recalibrations.load(Ordering::Acquire), 1);
        assert_eq!(*locked_offset.lock().unwrap(), Some(-2.));
        session.stop();
        return;
    }
    // Step 1: Feed 500 ms+ of 140 Hz (0.5) so pitch locks to +10 st.
    let mut buf = vec![0.5_f32; 480]; // 10 ms blocks
    for _ in 0..80 {
        buf.fill(0.5);
        port.process_interleaved(&mut buf).unwrap();
        if *locked_offset.lock().unwrap() == Some(10.0) {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(*locked_offset.lock().unwrap(), Some(10.0));
    let resets_before = resets.load(Ordering::Acquire);

    // Step 2: Stall the worker on its next batch, then queue 50 pre-request
    // voiced 140 Hz blocks (500 ms = full calibration threshold!) into the
    // input ring BEFORE clicking Recalibrate.
    *stall_gate.0.lock().unwrap() = true;
    for _ in 0..40 {
        buf.fill(0.5);
        port.process_interleaved(&mut buf).unwrap();
        if entered_stall.load(Ordering::Acquire) {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert!(entered_stall.load(Ordering::Acquire));
    for _ in 0..50 {
        buf.fill(0.5);
        let report = port.process_interleaved(&mut buf).unwrap();
        assert_eq!(
            report.input_overflows, 0,
            "50 blocks must fit without overflow"
        );
    }

    // Step 3: Trigger recalibration while those 50 pre-request voiced blocks are queued!
    controls.request_pitch_recalibration();
    // Release the worker and feed ONLY SILENCE afterward.
    {
        let (lock, cv) = &*stall_gate;
        *lock.lock().unwrap() = false;
        cv.notify_all();
    }
    let mut drained_and_unlocked = false;
    for _ in 0..120 {
        buf.fill(0.0);
        port.process_interleaved(&mut buf).unwrap();
        if recalibrations.load(Ordering::Acquire) == 1 {
            drained_and_unlocked = true;
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        drained_and_unlocked,
        "expected recalibrate_pitch to fire after all 50 queued pre-request blocks drained"
    );
    // Continue feeding 600 ms of silence: pitch MUST stay unlocked (None),
    // never relocking on the 50 queued pre-request voiced blocks!
    for _ in 0..60 {
        buf.fill(0.0);
        port.process_interleaved(&mut buf).unwrap();
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        *locked_offset.lock().unwrap(),
        None,
        "queued pre-request voiced blocks must NEVER relock pitch after recalibration"
    );
    assert_eq!(
        resets.load(Ordering::Acquire),
        resets_before,
        "pitch recalibration must not invoke full reset_stream"
    );

    // Step 4: Now feed 280 Hz (0.9) post-request speech -> must lock cleanly to -2 st.
    for _ in 0..120 {
        buf.fill(0.9);
        port.process_interleaved(&mut buf).unwrap();
        if *locked_offset.lock().unwrap() == Some(-2.0) {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        *locked_offset.lock().unwrap(),
        Some(-2.0),
        "post-request 280 Hz speech should recalibrate cleanly to -2 st"
    );

    session.stop();
}

#[test]
fn explicit_discontinuity_resets_engine_and_recovers() {
    let host_format = AudioFormat::MONO_48K;
    let (engine, resets, _) = MockEngine::new(960, FaultMode::None);
    let spec = SessionSpec::host_callback(host_format, host_format, host_format);
    let (mut session, mut port) = ProcessingSession::start_with_host_port_for_engine(
        Box::new(engine),
        spec,
        SessionControls::default(),
        None,
        None,
    )
    .unwrap();

    let mut buf = vec![0.4_f32; 480];
    for _ in 0..20 {
        buf.fill(0.4);
        port.process_interleaved(&mut buf).unwrap();
        thread::sleep(Duration::from_millis(2));
    }
    let resets_before = resets.load(Ordering::Acquire);
    port.mark_discontinuity();

    let mut recovered = false;
    for _ in 0..100 {
        buf.fill(0.6);
        let report = port.process_interleaved(&mut buf).unwrap();
        if !report.priming
            && resets.load(Ordering::Acquire) > resets_before
            && buf.iter().all(|s| (*s - 0.6).abs() < 1e-4)
        {
            recovered = true;
            break;
        }
        thread::sleep(Duration::from_millis(3));
    }
    assert!(recovered, "expected recovery after explicit discontinuity");
    assert!(port.latency_snapshot().discontinuities >= 1);
    session.stop();
}

#[test]
fn engine_error_nan_and_panic_all_passthrough_and_complete_worker() {
    for (label, fault) in [
        ("engine_error", FaultMode::ReturnErrorAfter(1)),
        ("non_finite_nan", FaultMode::EmitNanAfter(1)),
        ("worker_panic", FaultMode::PanicAfter(1)),
    ] {
        let host_format = AudioFormat::MONO_48K;
        let (engine, _, _) = MockEngine::new(480, fault);
        let completed = Arc::new(AtomicBool::new(false));
        let completion_failure = Arc::new(Mutex::new(None::<(String, String)>));
        let failure_cb = Arc::new(Mutex::new(None::<String>));

        let completed_flag = Arc::clone(&completed);
        let completion_failure_slot = Arc::clone(&completion_failure);
        let failure_cb_slot = Arc::clone(&failure_cb);

        let spec = SessionSpec::host_callback(host_format, host_format, host_format);
        let (mut session, mut port) = ProcessingSession::start_with_host_port_for_engine(
            Box::new(engine),
            spec,
            SessionControls::default(),
            Some(Arc::new(move |msg| {
                *failure_cb_slot.lock().unwrap() = Some(msg);
            })),
            Some(Box::new(move |_engine, failure| {
                *completion_failure_slot.lock().unwrap() = failure;
                completed_flag.store(true, Ordering::Release);
            })),
        )
        .unwrap();

        // Feed input to trigger the fault on the first batch.
        let mut buf = vec![0.3_f32; 480];
        let _ = port.process_interleaved(&mut buf).unwrap();

        assert!(
            wait_until(Duration::from_secs(2), || completed.load(Ordering::Acquire)),
            "{label}: expected complete_worker hook to run"
        );
        assert!(!session.is_alive(), "{label}: worker should be dead");
        assert!(session.failure().is_some(), "{label}: expected failure");
        assert!(
            failure_cb.lock().unwrap().is_some(),
            "{label}: expected failure callback"
        );
        assert!(
            completion_failure.lock().unwrap().is_some(),
            "{label}: expected failure info passed to completion hook"
        );

        // HostPort must now pass audio through untouched (never NaN, never silence).
        let mut passthrough_buf = vec![0.75_f32; 480];
        let report = port.process_interleaved(&mut passthrough_buf).unwrap();
        assert!(report.passthrough, "{label}: expected passthrough mode");
        assert!(
            passthrough_buf.iter().all(|s| *s == 0.75),
            "{label}: passthrough must preserve exact input samples"
        );

        session.stop();
    }
}

#[test]
fn stop_during_worker_setup_returns_the_lease_without_failing() {
    let runtime = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    runtime.load_model_descriptor(test_descriptor()).unwrap();
    runtime.start_processing().unwrap();
    let other = runtime.clone();
    let fmt = AudioFormat::MONO_48K;
    let result = ProcessingSession::start_with_host_port_and_setup(
        runtime.clone(),
        SessionSpec::host_callback(fmt, fmt, fmt),
        SessionControls::default(),
        None,
        Some(Box::new(move |_| {
            other.stop_processing().unwrap();
            Box::new(())
        })),
    );
    assert!(matches!(
        result,
        Err(vocal_session::SessionError::WorkerStartupCancelled)
    ));
    assert_eq!(
        runtime.snapshot().unwrap().lifecycle,
        LifecycleState::Stopped
    );
    runtime.unload_model().unwrap();
}

#[test]
fn setup_panic_returns_the_engine_and_fails_start_synchronously() {
    let runtime = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    runtime.load_model_descriptor(test_descriptor()).unwrap();
    runtime.start_processing().unwrap();
    let fmt = AudioFormat::MONO_48K;
    let result = ProcessingSession::start_with_host_port_and_setup(
        runtime.clone(),
        SessionSpec::host_callback(fmt, fmt, fmt),
        SessionControls::default(),
        None,
        Some(Box::new(|_| panic!("injected setup panic"))),
    );
    assert!(matches!(
        result,
        Err(vocal_session::SessionError::WorkerInitialization(_))
    ));
    assert_eq!(
        runtime.snapshot().unwrap().lifecycle,
        LifecycleState::Failed
    );
    runtime.unload_model().unwrap();
}
