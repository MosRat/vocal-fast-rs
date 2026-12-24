use super::*;
use std::time::UNIX_EPOCH;

fn descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "fixture".into(),
        display_name: "Fixture".into(),
        architecture: "rvc-v1".into(),
        sample_rate: 16_000,
        version: "v1".into(),
    }
}

#[test]
fn loaded_descriptor_resolves_pending_config_change() {
    let context = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    context
        .request(|s| {
            s.last_config_update = ConfigUpdateKind::LoadModelRequired;
            Ok(())
        })
        .unwrap();
    let snapshot = context.load_model_descriptor(descriptor()).unwrap();
    assert_eq!(snapshot.last_config_update, ConfigUpdateKind::Unchanged);
    assert_eq!(
        context.start_processing().unwrap().lifecycle,
        LifecycleState::Running
    );
}

#[test]
fn rollback_and_activation_require_a_running_session() {
    let context = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    assert!(context.abort_processing_start().is_err());
    context.load_model_descriptor(descriptor()).unwrap();
    context.start_processing().unwrap();
    let (generation, engine) = context.take_engine_for_worker().unwrap();
    context.stop_processing().unwrap();
    assert!(context.abort_processing_start().is_err());
    assert!(context.activate_worker(generation).is_err());
    assert_eq!(
        context
            .complete_worker(generation, engine, None)
            .unwrap()
            .lifecycle,
        LifecycleState::Stopped
    );
}

#[test]
fn failed_rebuild_after_aborting_a_worker_lease_sets_failure_state() {
    let context = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    context.load_model_descriptor(descriptor()).unwrap();
    context.start_processing().unwrap();
    let (_generation, _lease) = context.take_engine_for_worker().unwrap();
    context
        .request(|state| {
            // Force the replacement engine's configuration validation to fail.
            state.config.conversion.protect = f32::NAN;
            Ok(())
        })
        .unwrap();
    context
        .request(|state| {
            assert!(state.abort_processing_start().is_err());
            assert!(state.collect_memory);
            Ok(())
        })
        .unwrap();
    let snapshot = context.snapshot().unwrap();
    assert_eq!(snapshot.lifecycle, LifecycleState::Failed);
    assert!(snapshot.engine.is_none());
    assert!(snapshot.last_error.is_some());
}

#[cfg(panic = "unwind")]
#[test]
fn panicking_control_command_retires_its_actor() {
    let context = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    let result = context.request::<(), _>(|_| panic!("injected actor failure"));
    assert!(matches!(result, Err(RuntimeError::ControlClosed(_))));
    assert!(matches!(
        context.snapshot(),
        Err(RuntimeError::ControlClosed(_))
    ));
}

#[test]
fn context_starts_without_model_and_rejects_processing() {
    let context = RuntimeContext::new(RuntimeConfig::default()).expect("context");
    let error = context.start_processing().expect_err("missing model");
    assert!(matches!(error, RuntimeError::State { .. }));
}

#[test]
fn descriptor_load_uses_shared_lifecycle_and_supports_restart() {
    let format = vocal_types::AudioFormat::MONO_16K;
    let context = RuntimeContext::new(RuntimeConfig {
        input_format: format,
        output_format: format,
        ..RuntimeConfig::default()
    })
    .expect("context");
    let snapshot = context
        .load_model_descriptor(descriptor())
        .expect("load descriptor");
    assert_eq!(snapshot.lifecycle, LifecycleState::Ready);
    context.start_processing().expect("start");
    let output = context
        .process(&AudioChunk {
            format,
            samples: vec![0.0; 160],
            sequence: 4,
        })
        .expect("process");
    assert_eq!(output.sequence, 4);
    assert_eq!(output.samples.len(), 160);
    context.stop_processing().expect("stop");
    context.start_processing().expect("restart loaded engine");
}

#[test]
fn model_worker_owns_engine_between_start_and_completion() {
    let format = vocal_types::AudioFormat::MONO_16K;
    let context = RuntimeContext::new(RuntimeConfig {
        input_format: format,
        output_format: format,
        ..RuntimeConfig::default()
    })
    .expect("context");
    context.load_model_descriptor(descriptor()).expect("load");
    context.start_processing().expect("start");
    let (generation, engine) = context.take_engine_for_worker().expect("transfer engine");
    context
        .activate_worker(generation)
        .expect("activate worker");
    let snapshot = context.snapshot().expect("snapshot");
    assert!(snapshot.engine.is_some());
    let error = context
        .process(&AudioChunk {
            format,
            samples: vec![0.0; 160],
            sequence: 1,
        })
        .expect_err("worker owns engine");
    assert!(matches!(error, RuntimeError::State { .. }));
    context
        .complete_worker(generation, engine, None)
        .expect("return engine");
    context.stop_processing().expect("stop");
}

#[test]
fn stop_waits_for_worker_return_and_rejects_duplicate_completion() {
    let format = vocal_types::AudioFormat::MONO_16K;
    let context = RuntimeContext::new(RuntimeConfig {
        input_format: format,
        output_format: format,
        ..RuntimeConfig::default()
    })
    .expect("context");
    context.load_model_descriptor(descriptor()).expect("load");
    context.start_processing().expect("start");
    let (generation, engine) = context.take_engine_for_worker().expect("transfer engine");
    context
        .activate_worker(generation)
        .expect("activate worker");
    let stopping = context.stop_processing().expect("stop request");
    assert_eq!(stopping.lifecycle, LifecycleState::Stopping);
    let completed = context
        .complete_worker(generation, engine, None)
        .expect("return engine");
    assert_eq!(completed.lifecycle, LifecycleState::Stopped);

    assert!(matches!(
        context.take_engine_for_worker(),
        Err(RuntimeError::State { .. })
    ));
}

#[test]
fn clear_error_waits_until_worker_returns_engine() {
    let format = vocal_types::AudioFormat::MONO_16K;
    let context = RuntimeContext::new(RuntimeConfig {
        input_format: format,
        output_format: format,
        ..RuntimeConfig::default()
    })
    .expect("context");
    context.load_model_descriptor(descriptor()).expect("load");
    context.start_processing().expect("start");
    let (generation, engine) = context.take_engine_for_worker().expect("transfer");
    context
        .activate_worker(generation)
        .expect("activate worker");
    context
        .report_failure("audio.worker", "worker stopped")
        .expect("report failure");
    assert!(matches!(
        context.load_model_descriptor(descriptor()),
        Err(RuntimeError::State { .. })
    ));
    assert!(matches!(
        context.load_model("replacement.vfr"),
        Err(RuntimeError::State { .. })
    ));
    assert!(matches!(
        context.clear_error(),
        Err(RuntimeError::State { .. })
    ));
    context
        .complete_worker(generation, engine, None)
        .expect("return engine");
    assert_eq!(
        context.clear_error().expect("clear error").lifecycle,
        LifecycleState::Ready
    );
}

#[test]
fn aborted_worker_lease_cannot_replace_a_rebuilt_engine() {
    let format = vocal_types::AudioFormat::MONO_16K;
    let context = RuntimeContext::new(RuntimeConfig {
        input_format: format,
        output_format: format,
        ..RuntimeConfig::default()
    })
    .expect("context");
    context.load_model_descriptor(descriptor()).expect("load");
    context.start_processing().expect("start");
    let (generation, engine) = context.take_engine_for_worker().expect("transfer");

    let rollback = context.abort_processing_start().expect("rollback");
    assert_eq!(rollback.lifecycle, LifecycleState::Ready);
    assert!(rollback.engine.is_some());
    assert!(matches!(
        context.complete_worker(generation, engine, None),
        Err(RuntimeError::State { .. })
    ));
    assert!(context.snapshot().expect("snapshot").engine.is_some());
}

#[test]
fn stale_config_revision_is_rejected_without_mutation() {
    let context = RuntimeContext::new(RuntimeConfig::default()).expect("context");
    let config = RuntimeConfig {
        device: crate::DeviceConfig {
            queue_blocks: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let snapshot = context.update_config(config, 0).expect("update");
    assert_eq!(snapshot.config_revision, 1);
    let error = context
        .update_config(RuntimeConfig::default(), 0)
        .expect_err("stale update");
    assert!(matches!(error, RuntimeError::ConfigConflict { .. }));
    assert_eq!(context.config().unwrap().device.queue_blocks, 2);
}

#[test]
fn stale_backend_selection_leaves_model_and_configuration_untouched() {
    let context = RuntimeContext::new(RuntimeConfig::default()).expect("context");
    context.load_model_descriptor(descriptor()).expect("load");
    let selection = crate::ModelBackendSelection {
        expected_revision: 0,
        backend: RuntimeBackend::RvcCpu,
        automatic: false,
        artifacts_path: None,
        preserve_artifacts_path: false,
        directml_sources_path: None,
        directml_device_id: None,
    };
    assert!(matches!(
        context.load_model_with_backend("missing.vfr", selection),
        Err(RuntimeError::ConfigConflict { .. })
    ));
    let snapshot = context.snapshot().unwrap();
    assert_eq!(snapshot.lifecycle, LifecycleState::Ready);
    assert_eq!(snapshot.config.backend, RuntimeBackend::Passthrough);
    assert_eq!(snapshot.config_revision, 1);
    assert!(snapshot.engine.is_some());
}

#[test]
fn automatic_startup_and_missing_backend_recovery_use_catalog_policy() {
    let unavailable = crate::ProcessingBackendCatalog {
        cpu: Default::default(),
        recommended: RuntimeBackend::Passthrough,
        backends: vec![crate::BackendAvailability {
            backend: RuntimeBackend::Passthrough,
            available: true,
            reason: None,
            device: Some("CPU".into()),
            description: "Monitoring".into(),
            devices: Vec::new(),
            recommended_device_id: None,
        }],
    };
    let context = RuntimeContext::new(RuntimeConfig {
        backend: RuntimeBackend::TensorRtRtx,
        backend_auto: false,
        ..RuntimeConfig::default()
    })
    .unwrap();
    let notice = context
        .request(move |state| state.initialize_processing_backend(unavailable))
        .unwrap();
    assert!(notice.is_some());
    assert_eq!(
        context.config().unwrap().backend,
        RuntimeBackend::Passthrough
    );
    assert!(!context.config().unwrap().backend_auto);

    let available = crate::ProcessingBackendCatalog {
        cpu: Default::default(),
        recommended: RuntimeBackend::TensorRtRtx,
        backends: vec![crate::BackendAvailability {
            backend: RuntimeBackend::TensorRtRtx,
            available: true,
            reason: None,
            device: Some("GPU".into()),
            description: "GPU conversion".into(),
            devices: Vec::new(),
            recommended_device_id: None,
        }],
    };
    let automatic = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    automatic
        .request(move |state| state.initialize_processing_backend(available))
        .unwrap();
    assert_eq!(
        automatic.config().unwrap().backend,
        RuntimeBackend::TensorRtRtx
    );
    assert!(automatic.snapshot().unwrap().engine.is_none());
}

#[cfg(not(feature = "tensorrt-rtx"))]
#[test]
fn unavailable_backend_is_rejected_without_replacing_the_idle_engine() {
    let context = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    context.load_model_descriptor(descriptor()).unwrap();
    let mut config = context.config().unwrap();
    config.backend = RuntimeBackend::TensorRtRtx;
    assert!(matches!(
        context.update_config(config, 1),
        Err(RuntimeError::Engine(
            vocal_engine::EngineError::BackendUnavailable(_)
        ))
    ));
    assert_eq!(
        context.config().unwrap().backend,
        RuntimeBackend::Passthrough
    );
    assert!(context.snapshot().unwrap().engine.is_some());
    context
        .start_processing()
        .expect("old engine is still usable");
}

#[test]
fn pending_model_or_plan_changes_cannot_start_an_obsolete_engine() {
    let context = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    context.load_model_descriptor(descriptor()).unwrap();
    let mut config = context.config().unwrap();
    config.model_path = Some("replacement.vfr".into());
    context.update_config(config, 1).unwrap();
    assert!(context.start_processing().is_err());
}

#[test]
fn idle_hot_reload_keeps_engine_state() {
    let context = RuntimeContext::new(RuntimeConfig::default()).expect("context");
    context.load_model_descriptor(descriptor()).expect("load");
    context.start_processing().expect("start");
    context
        .process(&AudioChunk {
            format: vocal_types::AudioFormat::MONO_48K,
            samples: vec![0.0; 480],
            sequence: 1,
        })
        .expect("first block");
    context.stop_processing().expect("stop");

    let mut config = context.config().expect("config");
    config.conversion.pitch_semitones = 1.0;
    let snapshot = context.update_config(config, 1).expect("hot reload");
    assert_eq!(snapshot.last_config_update, ConfigUpdateKind::HotReload);

    context.start_processing().expect("restart");
    context
        .process(&AudioChunk {
            format: vocal_types::AudioFormat::MONO_48K,
            samples: vec![0.0; 480],
            sequence: 2,
        })
        .expect("second block");
    assert_eq!(
        context.snapshot().unwrap().engine.unwrap().processed_chunks,
        2
    );
}

#[test]
fn pending_model_path_prevents_follow_up_engine_reload() {
    // Descriptor-only fixture exercises deferred replacement without
    // advertising an uncompiled CPU backend in capability discovery.
    let context = RuntimeContext::new(RuntimeConfig {
        backend: RuntimeBackend::RvcCpu,
        ..Default::default()
    })
    .expect("context");
    context.load_model_descriptor(descriptor()).expect("load");

    let mut config = context.config().expect("config");
    config.model_path = Some("pending.vfrm".into());
    let snapshot = context
        .update_config(config.clone(), 1)
        .expect("select model");
    assert_eq!(
        snapshot.last_config_update,
        ConfigUpdateKind::LoadModelRequired
    );

    config.backend = RuntimeBackend::Passthrough;
    let snapshot = context
        .update_config(config, snapshot.config_revision)
        .expect("defer backend change");
    assert_eq!(
        snapshot.last_config_update,
        ConfigUpdateKind::LoadModelRequired
    );
    assert_eq!(snapshot.model.unwrap().id, "fixture");
}

#[test]
fn clear_error_restores_loaded_engine_to_ready() {
    let context = RuntimeContext::new(RuntimeConfig::default()).expect("context");
    context.load_model_descriptor(descriptor()).expect("load");
    context
        .report_failure("test.failure", "test failure")
        .expect("report");
    let snapshot = context.clear_error().expect("clear");
    assert_eq!(snapshot.lifecycle, LifecycleState::Ready);
    assert!(snapshot.last_error.is_none());
}

#[test]
fn prepared_model_config_commit_is_atomic_and_revision_checked() {
    let context = RuntimeContext::new(RuntimeConfig::default()).unwrap();
    let original = context.load_model_descriptor(descriptor()).unwrap();
    let mut candidate = original.config.clone();
    candidate.device.queue_blocks = 2;
    assert!(
        context
            .load_model_with_config(
                "missing-voice.vfrm",
                candidate.clone(),
                original.config_revision - 1
            )
            .is_err()
    );
    assert!(
        context
            .load_model_with_config(
                "missing-voice.vfrm",
                candidate.clone(),
                original.config_revision
            )
            .is_err()
    );
    let failed = context.snapshot().unwrap();
    assert_eq!(failed.config_revision, original.config_revision);
    assert_eq!(
        failed.config.device.queue_blocks,
        original.config.device.queue_blocks
    );
    assert_eq!(failed.model.unwrap().id, original.model.unwrap().id);
    assert!(failed.engine.is_some());
    context.clear_error().unwrap();

    let path = std::env::temp_dir().join(format!(
        "prepared-model-{}-{}.vfrm",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    vocal_model::write_cache(
        &path,
        &vocal_model::ModelPackage {
            manifest: vocal_model::RvcModelManifest {
                id: "prepared".into(),
                display_name: "Prepared voice".into(),
                architecture: "rvc-v2".into(),
                version: "v2".into(),
                sample_rate: 48_000,
                model_file: "voice.pth".into(),
                index_file: None,
                source: "test".into(),
                notes: None,
            },
            metadata: serde_json::json!({}),
            tensors: vec![vocal_model::Tensor::byte_tensor("rvc.pth", vec![1, 2, 3])],
        },
    )
    .unwrap();
    let loaded = context
        .load_model_with_config(
            path.display().to_string(),
            candidate.clone(),
            original.config_revision,
        )
        .unwrap();
    assert_eq!(loaded.config_revision, original.config_revision + 1);
    assert_eq!(loaded.config.device.queue_blocks, 2);
    assert_eq!(loaded.model.unwrap().id, "prepared");
    assert_eq!(loaded.lifecycle, LifecycleState::Ready);
    context.start_processing().unwrap();
    let (generation, engine) = context.take_engine_for_worker().unwrap();
    assert!(
        context
            .load_model_with_config(
                path.display().to_string(),
                candidate,
                loaded.config_revision
            )
            .is_err()
    );
    assert_eq!(
        context.snapshot().unwrap().config_revision,
        loaded.config_revision
    );
    context.stop_processing().unwrap();
    context.complete_worker(generation, engine, None).unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn model_catalog_scans_metadata_without_loading_payload_and_prefers_cache() {
    let root = std::env::temp_dir().join(format!(
        "vocal-runtime-models-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).expect("create model root");
    let manifest = serde_json::json!({
        "id": "fixture",
        "display_name": "Fixture",
        "architecture": "rvc-v2",
        "version": "1",
        "sample_rate": 32000,
        "model_file": "model.pth",
        "index_file": null,
        "source": "test",
        "notes": null
    });
    std::fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .expect("write manifest");
    std::fs::write(root.join("model.pth"), [0_u8; 4]).expect("write model");

    let cache = vocal_model::ModelPackage {
        manifest: serde_json::from_value(manifest).unwrap(),
        metadata: serde_json::json!({}),
        tensors: vec![vocal_model::Tensor::byte_tensor("rvc.pth", vec![1, 2, 3])],
    };
    vocal_model::write_cache(root.join("fixture.vfrm"), &cache).expect("write cache");

    let context = RuntimeContext::new(RuntimeConfig::default()).expect("context");
    let catalog = context
        .scan_model_directory(root.to_string_lossy().into_owned())
        .unwrap();
    assert_eq!(catalog.entries.len(), 1);
    assert_eq!(catalog.entries[0].kind, ModelArtifactKind::Vfrm);
    assert_eq!(catalog.entries[0].model.id, "fixture");
    assert!(catalog.entries[0].components.synth.present);
    assert!(catalog.issues.is_empty());
    let imported = root.join("imported");
    std::fs::create_dir(&imported).unwrap();
    vocal_model::write_cache(imported.join("model.vfrm"), &cache).unwrap();
    let hidden = root.join(".import-staging");
    std::fs::create_dir(&hidden).unwrap();
    vocal_model::write_cache(hidden.join("model.vfrm"), &cache).unwrap();
    let refreshed = context
        .scan_model_directory(root.to_string_lossy().into_owned())
        .unwrap();
    assert_eq!(
        refreshed.entries.len(),
        2,
        "imported records stay visible, staging stays hidden"
    );
    // Two distinct VFRM files in the same folder with the same model ID must both be kept.
    vocal_model::write_cache(root.join("fixture-alt.vfrm"), &cache).unwrap();
    let with_variant = context
        .scan_model_directory(root.to_string_lossy().into_owned())
        .unwrap();
    assert_eq!(with_variant.entries.len(), 3);
    std::fs::remove_dir_all(root).expect("remove model root");
}

#[test]
fn unload_and_backend_switch_clear_inherited_tensorrt_artifacts_while_preserving_fresh_configs() {
    let dir = std::env::temp_dir().join(format!(
        "vocal-trt-unload-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let write_voice = |name: &str, id: &str| {
        let path = dir.join(name);
        let manifest = serde_json::json!({
            "id": id,
            "display_name": id,
            "architecture": "rvc-v2",
            "version": "1",
            "sample_rate": 40000,
            "model_file": "model.pth",
            "index_file": null,
            "source": "test",
            "notes": null
        });
        let cache = vocal_model::ModelPackage {
            manifest: serde_json::from_value(manifest).unwrap(),
            metadata: serde_json::json!({}),
            tensors: vec![vocal_model::Tensor::byte_tensor("rvc.pth", vec![1, 2, 3])],
        };
        vocal_model::write_cache(&path, &cache).unwrap();
        path
    };
    let voice_a = write_voice("voice-a.vfrm", "voice-a");
    let voice_b = write_voice("voice-b.vfrm", "voice-b");

    // 1. Unload clears inherited TensorRT artifacts.
    let runtime = RuntimeContext::new(RuntimeConfig::default()).expect("context");
    runtime.load_model_descriptor(descriptor()).unwrap();
    runtime
        .request({
            let voice_a_path = voice_a.display().to_string();
            move |state| {
                state.config.backend = RuntimeBackend::TensorRtRtx;
                state.config.model_path = Some(voice_a_path.clone());
                state.loaded_model_path = Some(voice_a_path);
                state.config.tensorrt.artifacts_path = Some("plans/voice-a/pipeline.json".into());
                state.config.tensorrt_artifacts_path = Some("plans/voice-a/pipeline.json".into());
                Ok(())
            }
        })
        .unwrap();

    let unloaded = runtime.unload_model().unwrap();
    assert!(unloaded.model.is_none());
    assert!(unloaded.config.model_path.is_none());
    assert!(unloaded.config.tensorrt.artifacts_path.is_none());
    assert!(unloaded.config.tensorrt_artifacts_path.is_none());

    // 2. Loading voice B on Passthrough/CPU after voice A on TensorRT clears
    // voice A's TensorRT artifacts so switching back to TensorRT cannot
    // silently reuse voice A's Synth plan.
    runtime
        .request({
            let voice_a_path = voice_a.display().to_string();
            move |state| {
                state.config.backend = RuntimeBackend::Passthrough;
                state.config.model_path = Some(voice_a_path.clone());
                state.loaded_model_path = Some(voice_a_path);
                state.config.tensorrt.artifacts_path = Some("plans/voice-a/pipeline.json".into());
                state.config.tensorrt_artifacts_path = Some("plans/voice-a/pipeline.json".into());
                Ok(())
            }
        })
        .unwrap();
    let loaded_b = runtime
        .load_model(voice_b.to_string_lossy().into_owned())
        .unwrap();
    assert!(loaded_b.config.tensorrt.artifacts_path.is_none());
    assert!(loaded_b.config.tensorrt_artifacts_path.is_none());

    // 3. A freshly constructed RuntimeContext with pre-populated TensorRT
    // artifacts and no prior loaded model (the FFI/CLI startup pattern) keeps
    // its prepared artifacts intact when loading its target voice.
    let mut fresh_cfg = RuntimeConfig {
        backend: RuntimeBackend::Passthrough,
        tensorrt_artifacts_path: Some("plans/fresh-b/pipeline.json".into()),
        ..RuntimeConfig::default()
    };
    fresh_cfg.tensorrt.artifacts_path = Some("plans/fresh-b/pipeline.json".into());
    let fresh = RuntimeContext::new(fresh_cfg).unwrap();
    let loaded_fresh = fresh
        .load_model(voice_b.to_string_lossy().into_owned())
        .unwrap();
    assert_eq!(
        loaded_fresh.config.tensorrt.artifacts_path.as_deref(),
        Some("plans/fresh-b/pipeline.json")
    );

    // 4. Autosaving a custom manifest while on voice B, then switching to voice
    // A WITHOUT explicitly preserving artifacts for A clears voice B's custom
    // manifest instead of reusing it across voices.
    let mut custom_for_b = loaded_fresh.config.clone();
    custom_for_b.tensorrt.artifacts_path = Some("plans/custom-b/pipeline.json".into());
    custom_for_b.tensorrt_artifacts_path = Some("plans/custom-b/pipeline.json".into());
    let updated_b = fresh
        .update_config(custom_for_b, loaded_fresh.config_revision)
        .unwrap();
    let switched_to_a = fresh
        .load_model(voice_a.to_string_lossy().into_owned())
        .unwrap();
    assert!(switched_to_a.config.tensorrt.artifacts_path.is_none());

    // 5. Explicitly confirming a custom manifest for the newly selected voice
    // via `preserve_artifacts_path: true` preserves it across the voice switch.
    let mut custom_for_b_again = switched_to_a.config.clone();
    custom_for_b_again.tensorrt.artifacts_path = Some("plans/custom-b/pipeline.json".into());
    custom_for_b_again.tensorrt_artifacts_path = Some("plans/custom-b/pipeline.json".into());
    let autosaved = fresh
        .update_config(custom_for_b_again, switched_to_a.config_revision)
        .unwrap();
    let loaded_b_override = fresh
        .load_model_with_backend(
            voice_b.to_string_lossy().into_owned(),
            crate::ModelBackendSelection {
                expected_revision: autosaved.config_revision,
                backend: RuntimeBackend::Passthrough,
                automatic: false,
                artifacts_path: Some("plans/custom-b/pipeline.json".into()),
                preserve_artifacts_path: true,
                directml_sources_path: None,
                directml_device_id: None,
            },
        )
        .unwrap();
    assert_eq!(
        loaded_b_override.config.tensorrt.artifacts_path.as_deref(),
        Some("plans/custom-b/pipeline.json")
    );
    let _ = updated_b;

    let _ = std::fs::remove_dir_all(dir);
}
