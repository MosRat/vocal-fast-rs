use super::AppState;
use crate::audio::AudioSession;
use crate::config::GuiConfig;
use crate::error::{GuiError, GuiResult};
use crate::preparation::{PreparationKind, PreparationPhase};
use crate::snapshot::BootPhase;
use crate::startup::StartupResources;
use vocal_runtime::RuntimeBackend;
use vocal_types::LifecycleState;

#[test]
fn snapshot_releases_state_before_joining_failed_worker() {
    let state = AppState::new(GuiConfig::default());
    let reporter = state.clone();
    let (reported, completed) = std::sync::mpsc::channel();
    state.lock().unwrap().audio = Some(AudioSession::failed_worker(move || {
        reporter.report(&GuiError::Audio("test worker exited".into()));
        reported.send(()).unwrap();
    }));
    let (done, observed) = std::sync::mpsc::channel();
    std::thread::spawn(move || done.send(state.snapshot()).unwrap());
    let snapshot = observed
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("snapshot must complete")
        .unwrap();
    completed
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("worker error report must complete");
    assert!(!snapshot.audio.active);
    assert_eq!(snapshot.lifecycle, LifecycleState::Failed);
}

#[test]
fn terminal_audio_report_reaps_session_without_polling() {
    let state = AppState::new(GuiConfig::default());
    let (done, observed) = std::sync::mpsc::channel();
    state.lock().unwrap().audio = Some(AudioSession::failed_worker(move || {
        done.send(()).unwrap();
    }));
    state.report(&GuiError::Audio("device stopped".into()));
    observed
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("terminal audio report must retire the failed session");
    assert!(state.lock().unwrap().audio.is_none());
}

#[test]
fn failed_session_finishes_before_next_lifecycle_command() {
    use std::{sync::mpsc, time::Duration};
    let state = AppState::new(GuiConfig::default());
    let (entered, joining) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    state.lock().unwrap().audio = Some(AudioSession::failed_worker(move || {
        entered.send(()).unwrap();
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
    }));
    state.report(&GuiError::Audio("device stopped".into()));
    joining.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(state.command_lock.try_lock().is_err());
    let (done, cleared) = mpsc::channel();
    std::thread::spawn(move || done.send(state.clear_error()).unwrap());
    release.send(()).unwrap();
    let snapshot = cleared
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert!(snapshot.last_error.is_none());
}

#[test]
fn routing_revision_conflict_never_runs_the_external_action() {
    let state = AppState::new(GuiConfig::default());
    let error = state
        .with_idle_routing(1, "routing_apply", |_, _| -> GuiResult<()> {
            panic!("stale routing must not touch the external mixer");
        })
        .unwrap_err();
    assert!(matches!(
        error,
        GuiError::ConfigConflict {
            expected: 1,
            actual: 0
        }
    ));
}

#[test]
fn routing_endpoint_update_cancels_saved_model_restore() {
    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    state
        .with_idle_routing(0, "routing_apply", |runtime, mut config| {
            config.device.input_device = Some("microphone".into());
            config.device.output_device = Some("banana-aux".into());
            runtime.update_config(config, 0)?;
            Ok(())
        })
        .unwrap();
    let snapshot = state.snapshot().unwrap();
    assert!(!snapshot.model_restore_pending);
    assert_eq!(snapshot.config_revision, 1);
    assert_eq!(
        snapshot.config.device.output_device.as_deref(),
        Some("banana-aux")
    );
}

#[test]
fn failed_idle_pipeline_candidate_reports_without_poisoning_active_engine() {
    let state = AppState::new(GuiConfig::default());
    state
        .lock()
        .unwrap()
        .runtime
        .load_model_descriptor(vocal_types::ModelDescriptor {
            id: "fixture".into(),
            display_name: "Fixture".into(),
            architecture: "rvc-v2".into(),
            sample_rate: 40000,
            version: "2".into(),
        })
        .unwrap();
    let error = GuiError::idle_update(vocal_runtime::RuntimeError::Engine(
        vocal_engine::EngineError::BackendUnavailable("candidate GPU pipeline failed".into()),
    ));
    state.report(&error);
    let failed = state.snapshot().unwrap();
    assert_eq!(failed.lifecycle, LifecycleState::Ready);
    assert_eq!(failed.engine.unwrap().state, LifecycleState::Ready);
    assert_eq!(failed.last_error.unwrap().code, "config_update_failed");
    assert_eq!(
        state
            .update_config(failed.config, failed.config_revision)
            .unwrap()
            .lifecycle,
        LifecycleState::Ready
    );
    assert!(state.snapshot().unwrap().last_error.is_none());
}

fn startup_resources() -> StartupResources {
    StartupResources {
        audio_devices: None,
        processing_backends: vocal_runtime::ProcessingBackendCatalog {
            cpu: Default::default(),
            recommended: RuntimeBackend::Passthrough,
            backends: Vec::new(),
        },
        saved_model: Some(crate::startup::StartupModel {
            path: "nonexistent-startup-model.vfrm".into(),
            summary: vocal_runtime::ModelSummary {
                id: "saved".into(),
                display_name: "Saved voice".into(),
                architecture: "rvc".into(),
                version: "2".into(),
                sample_rate: 48000,
                feature_dims: 768,
                uses_f0: true,
            },
            components: vocal_model::ModelComponents::default(),
        }),
        notices: Vec::new(),
    }
}

#[test]
fn shell_ready_does_not_load_weights_or_create_an_engine() {
    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    let snapshot = state.snapshot().unwrap();
    assert_eq!(snapshot.boot.phase, BootPhase::Ready);
    assert!(snapshot.model.is_none());
    assert!(snapshot.engine.is_none());
    assert!(snapshot.model_restore_pending);
    assert_eq!(snapshot.preparation.phase, PreparationPhase::Idle);
}

#[test]
fn failed_restore_is_claimed_once_and_never_changes_shell_readiness() {
    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    state
        .restore_saved_model(0)
        .expect_err("missing saved model");
    let failed = state.snapshot().unwrap();
    assert_eq!(failed.boot.phase, BootPhase::Ready);
    assert_eq!(failed.preparation.phase, PreparationPhase::Failed);
    assert!(!failed.model_restore_pending);
    let repeated = state.restore_saved_model(0).unwrap();
    assert_eq!(
        repeated.preparation.operation_id,
        failed.preparation.operation_id
    );
    assert_eq!(state.clear_error().unwrap().boot.phase, BootPhase::Ready);
}

#[test]
fn manual_model_action_or_configuration_change_cancels_saved_restore() {
    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    let saved = state.update_config(GuiConfig::default(), 0).unwrap();
    assert!(!saved.model_restore_pending);
    assert_eq!(
        state
            .restore_saved_model(1)
            .unwrap()
            .preparation
            .operation_id,
        saved.preparation.operation_id
    );

    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    state.unload_model().unwrap();
    assert!(!state.snapshot().unwrap().model_restore_pending);

    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    state
        .load_model("manual-nonexistent-model.vfrm".into())
        .unwrap_err();
    let failed = state.snapshot().unwrap();
    assert!(!failed.model_restore_pending);
    assert_eq!(
        state
            .restore_saved_model(0)
            .unwrap()
            .preparation
            .operation_id,
        failed.preparation.operation_id
    );
}

#[test]
fn stale_restore_revision_does_not_start_preparation() {
    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    assert!(matches!(
        state.restore_saved_model(99),
        Err(GuiError::ConfigConflict { actual: 0, .. })
    ));
    assert_eq!(
        state.snapshot().unwrap().preparation.phase,
        PreparationPhase::Idle
    );
}

#[test]
fn startup_catalog_and_status_do_not_acquire_the_runtime_lock() {
    let state = AppState::new(GuiConfig::default());
    state.finish_startup(startup_resources()).unwrap();
    let _runtime_lock = state.lock().unwrap();
    assert!(state.startup_resources().unwrap().saved_model.is_some());
    assert_eq!(state.startup.status().unwrap().phase, BootPhase::Ready);
}

#[test]
fn progress_does_not_acquire_the_runtime_state_lock() {
    let state = AppState::new(GuiConfig::default());
    let _runtime_lock = state.lock().unwrap();
    let progress = state.preparation.begin(PreparationKind::LoadModel);
    progress.report(PreparationPhase::LoadingEngine, "Loading engine");
    assert_eq!(
        state.preparation.snapshot().phase,
        PreparationPhase::LoadingEngine
    );
    progress.report(PreparationPhase::Ready, "Ready");
}

#[test]
fn failed_model_load_reports_the_cause_and_allows_a_new_operation() {
    let state = AppState::new(GuiConfig::default());
    state
        .load_model("nonexistent-model.vfrm".into())
        .expect_err("missing model");
    let failed = state.snapshot().unwrap().preparation;
    assert_eq!(failed.phase, PreparationPhase::Failed);
    assert!(failed.message.contains("nonexistent-model"));
    let ready = state
        .update_config(GuiConfig::default(), 0)
        .unwrap()
        .preparation;
    assert_eq!(ready.phase, PreparationPhase::Ready);
    assert!(ready.operation_id > failed.operation_id);
}

#[test]
fn configuration_revision_is_optimistic_and_monotonic() {
    let state = AppState::new(GuiConfig::default());
    let config = GuiConfig {
        device: vocal_runtime::DeviceConfig {
            input_device: Some("revision-test-input".into()),
            ..Default::default()
        },
        ..GuiConfig::default()
    };
    let snapshot = state.update_config(config, 0).expect("update config");
    assert_eq!(snapshot.config_revision, 1);
    let error = state
        .update_config(GuiConfig::default(), 0)
        .expect_err("stale revision must fail");
    assert!(matches!(error, GuiError::ConfigConflict { actual: 1, .. }));
}

#[test]
fn start_requires_a_loaded_engine() {
    let state = AppState::new(GuiConfig::default());
    let error = state.start().expect_err("missing model must fail");
    assert!(matches!(error, GuiError::InvalidState { .. }));
}

#[test]
fn unload_clears_model_state_and_advances_revision() {
    let state = AppState::new(GuiConfig::default());
    let snapshot = state.unload_model().expect("unload without model");
    assert_eq!(snapshot.lifecycle, LifecycleState::Created);
    assert_eq!(snapshot.config_revision, 1);
    assert!(snapshot.model.is_none());
    assert!(snapshot.config.model_path.is_none());
}

#[test]
fn snapshot_exposes_independent_subsystem_states() {
    let state = AppState::new(GuiConfig::default());
    let snapshot = state.snapshot().expect("snapshot");
    assert_eq!(snapshot.boot.phase, BootPhase::Starting);
    assert_eq!(snapshot.status.session, LifecycleState::Created);
    assert_eq!(snapshot.status.model, LifecycleState::Created);
    assert_eq!(snapshot.status.engine, LifecycleState::Created);
    assert_eq!(snapshot.status.audio, LifecycleState::Stopped);
}

#[test]
fn stop_is_idempotent_when_no_audio_session_exists() {
    let state = AppState::new(GuiConfig::default());
    let snapshot = state.stop().expect("stop without session");
    assert_eq!(snapshot.lifecycle, LifecycleState::Created);
    assert_eq!(snapshot.boot.phase, BootPhase::Starting);
}

#[test]
fn live_conversion_updates_revision_and_rejects_stale_revision() {
    let state = AppState::new(GuiConfig::default());
    let mut conversion = state.snapshot().unwrap().config.conversion;
    conversion.pitch_semitones = 3.5;
    conversion.rms_mix_rate = 0.75;
    let updated = state.update_live_conversion(conversion, 0).unwrap();
    assert_eq!(updated.config_revision, 1);
    assert_eq!(updated.config.conversion.pitch_semitones, 3.5);
    assert_eq!(updated.config.conversion.rms_mix_rate, 0.75);
    let err = state
        .update_live_conversion(conversion, 0)
        .expect_err("stale revision must conflict");
    assert!(matches!(err, GuiError::ConfigConflict { actual: 1, .. }));
}

#[test]
fn subscription_does_not_wait_for_control_commands() {
    let app = AppState::new(GuiConfig::default());
    let _busy = app.command_lock.lock().unwrap();
    let subscriber = app.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let channel = tauri::ipc::Channel::new(|_| Ok(()));
        let _ = tx.send(subscriber.attach_channel("main".into(), channel));
    });
    rx.recv_timeout(std::time::Duration::from_secs(3))
        .unwrap()
        .unwrap();
}

#[test]
fn snapshots_skip_only_the_original_requesting_channel() {
    let app = AppState::new(GuiConfig::default());
    let (tx, rx) = std::sync::mpsc::channel();
    let channel = |name: &'static str| {
        let tx = tx.clone();
        tauri::ipc::Channel::new(move |body| {
            if let tauri::ipc::InvokeResponseBody::Json(json) = body {
                let message: serde_json::Value = serde_json::from_str(&json).unwrap();
                tx.send((name, message["sequence"].as_u64().unwrap()))
                    .unwrap();
            }
            Ok(())
        })
    };
    app.attach_channel("main".into(), channel("main")).unwrap();
    app.attach_channel("other".into(), channel("other"))
        .unwrap();
    let command = app.for_window("main");
    command.command_snapshot().unwrap();
    app.command_snapshot().unwrap();
    app.attach_channel("main".into(), channel("reload"))
        .unwrap();
    command.command_snapshot().unwrap();
    assert_eq!(
        rx.try_iter().collect::<Vec<_>>(),
        vec![
            ("other", 1),
            ("main", 1),
            ("other", 2),
            ("other", 3),
            ("reload", 1)
        ]
    );
}

#[test]
fn shutdown_signals_preparation_before_waiting_for_the_command_lock() {
    use std::time::{Duration, Instant};
    let state = AppState::new(GuiConfig::default());
    let busy = state.command_lock.lock().unwrap();
    let closing = state.clone();
    let task = std::thread::spawn(move || closing.shutdown());
    let deadline = Instant::now() + Duration::from_secs(5);
    while !state
        .shutting_down
        .load(std::sync::atomic::Ordering::Acquire)
    {
        assert!(
            Instant::now() < deadline,
            "shutdown blocked behind preparation"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(busy);
    task.join().unwrap().unwrap();
}
