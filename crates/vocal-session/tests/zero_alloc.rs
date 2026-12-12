use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use vocal_runtime::{RuntimeBackend, RuntimeConfig, RuntimeContext};
use vocal_session::{ProcessingSession, SessionControls, SessionSpec};
use vocal_types::{AudioFormat, ModelDescriptor};

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static AUDIO_THREAD_ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                AUDIO_THREAD_ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                AUDIO_THREAD_ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn with_zero_alloc_check<R>(f: impl FnOnce() -> R) -> R {
    static MEASURE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _measure = MEASURE.lock().unwrap();
    AUDIO_THREAD_ALLOCS.store(0, Ordering::SeqCst);
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let result = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let allocs = AUDIO_THREAD_ALLOCS.load(Ordering::SeqCst);
    assert_eq!(allocs, 0, "audio path performed {allocs} heap allocations");
    result
}

#[test]
fn host_port_callbacks_perform_zero_heap_allocations() {
    let host_format = AudioFormat {
        sample_rate: 48_000,
        channels: 2,
    };
    let config = RuntimeConfig {
        backend: RuntimeBackend::Passthrough,
        input_format: AudioFormat::MONO_48K,
        output_format: AudioFormat::MONO_48K,
        ..RuntimeConfig::default()
    };
    let runtime = RuntimeContext::new(config).unwrap();
    runtime
        .load_model_descriptor(ModelDescriptor {
            id: "zero-alloc".into(),
            display_name: "Zero Alloc".into(),
            architecture: "rvc-v2".into(),
            sample_rate: 48_000,
            version: "v2".into(),
        })
        .unwrap();
    runtime.start_processing().unwrap();

    let spec =
        SessionSpec::host_callback(host_format, AudioFormat::MONO_48K, AudioFormat::MONO_48K);
    let (mut session, mut port) = ProcessingSession::start_with_host_port(
        runtime.clone(),
        spec,
        SessionControls::default(),
        None,
    )
    .unwrap();

    // Pre-allocate host callback buffers outside the measured region (matching
    // OBS's pre-allocated audio planes). Include a 5000-frame callback larger
    // than the 4096-frame internal scratch chunk to verify chunking allocates 0.
    let mut left = vec![0.25_f32; 5000];
    let mut right = vec![-0.25_f32; 5000];
    let mut interleaved = vec![0.1_f32; 1024 * 2];

    // Warm up one call so any process-wide lazy state is initialized.
    {
        let mut planes: [&mut [f32]; 2] = [&mut left[..480], &mut right[..480]];
        port.process_planar(&mut planes, 480).unwrap();
    }

    with_zero_alloc_check(|| {
        for frames in [480_usize, 1024, 2048, 5000, 441] {
            let mut planes: [&mut [f32]; 2] = [&mut left[..frames], &mut right[..frames]];
            let report = port.process_planar(&mut planes, frames).unwrap();
            assert_eq!(report.frames_processed, frames);
        }
        for _ in 0..8 {
            let report = port.process_interleaved(&mut interleaved).unwrap();
            assert_eq!(report.frames_processed, 1024);
        }
    });

    thread::sleep(Duration::from_millis(5));
    runtime.stop_processing().unwrap();
    session.stop();
}

#[test]
fn passthrough_worker_reuses_its_output_across_batches() {
    use vocal_audio::{DuplexWorkerAdapter, StreamConfig, StreamIo, WorkerSchedule};
    use vocal_engine::{BackendKind, EngineConfig, create_engine};
    let mut engine = create_engine(EngineConfig::portable(
        BackendKind::Passthrough,
        ModelDescriptor {
            id: "zero-alloc".into(),
            display_name: "Passthrough".into(),
            architecture: "rvc-v2".into(),
            sample_rate: 16000,
            version: "v2".into(),
        },
    ))
    .unwrap();
    let format = AudioFormat::MONO_16K;
    let stream = StreamConfig {
        format,
        block_frames: 160,
        queue_blocks: 3,
    };
    let (mut device, mut worker) = StreamIo::new(stream).unwrap().split();
    let mut adapter = DuplexWorkerAdapter::with_batch_frames(&worker, format, format, 160).unwrap();
    for sequence in 0..9 {
        device.input.try_push(&[0.25; 160]).unwrap();
        let mut step = || {
            adapter
                .process_batch_into(
                    &mut worker,
                    WorkerSchedule::default(),
                    |fmt, input, _, output| {
                        engine
                            .process_samples_into(fmt, input, sequence, Default::default(), output)
                            .unwrap();
                        Ok(())
                    },
                )
                .unwrap()
        };
        let result = if sequence == 0 {
            step()
        } else {
            with_zero_alloc_check(step)
        };
        assert_eq!(result, (160, 160));
        assert_eq!(device.output.try_pop().unwrap().samples, [0.25; 160]);
    }
}
