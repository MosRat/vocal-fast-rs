use crate::*;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

struct Mixer {
    values: BTreeMap<String, f32>,
    fail_once: bool,
    writes: usize,
    a1: Option<String>,
    outputs: Vec<A1Output>,
    threads: Vec<std::thread::ThreadId>,
    dropped_on: Option<std::thread::ThreadId>,
}
impl Default for Mixer {
    fn default() -> Self {
        Self {
            values: Default::default(),
            fail_once: false,
            writes: 0,
            a1: Some("Headphones".into()),
            outputs: vec![
                A1Output {
                    id: "wdm:Headphones".into(),
                    name: "Headphones".into(),
                    hardware_id: "headphones".into(),
                    driver: A1Driver::Wdm,
                },
                A1Output {
                    id: "wdm:Speakers".into(),
                    name: "Speakers".into(),
                    hardware_id: "speakers".into(),
                    driver: A1Driver::Wdm,
                },
            ],
            threads: Vec::new(),
            dropped_on: None,
        }
    }
}
struct Fake {
    mixer: Arc<Mutex<Mixer>>,
    edition: i32,
}
impl RemoteControl for Fake {
    fn edition(&mut self) -> RoutingResult<i32> {
        Ok(self.edition)
    }
    fn version(&mut self) -> RoutingResult<String> {
        Ok("2.1.3.0".into())
    }
    fn start_banana(&mut self) -> RoutingResult<()> {
        Ok(())
    }
    fn show_banana(&mut self) -> RoutingResult<()> {
        Ok(())
    }
    fn refresh(&mut self) -> RoutingResult<()> {
        self.mixer
            .lock()
            .unwrap()
            .threads
            .push(std::thread::current().id());
        Ok(())
    }
    fn get_float(&mut self, parameter: &str) -> RoutingResult<f32> {
        Ok(*self
            .mixer
            .lock()
            .unwrap()
            .values
            .get(parameter)
            .unwrap_or(&0.0))
    }
    fn set_floats(&mut self, parameters: &[(String, f32)]) -> RoutingResult<()> {
        let mut mixer = self.mixer.lock().unwrap();
        mixer.writes += 1;
        if mixer.fail_once {
            mixer.fail_once = false;
            // Simulate partial delivery, so rollback must actually undo a write.
            for (p, v) in parameters.iter().take(2) {
                mixer.values.insert(p.clone(), *v);
            }
            return Err(RoutingError::Api {
                operation: "test".into(),
                code: -1,
            });
        }
        for (p, v) in parameters {
            mixer.values.insert(p.clone(), *v);
        }
        Ok(())
    }
    fn a1_device(&mut self) -> RoutingResult<Option<A1Output>> {
        Ok(self.mixer.lock().unwrap().a1.as_ref().map(|name| A1Output {
            id: format!("wdm:{name}"),
            name: name.clone(),
            hardware_id: String::new(),
            driver: A1Driver::Wdm,
        }))
    }
    fn output_devices(&mut self) -> RoutingResult<Vec<A1Output>> {
        Ok(self.mixer.lock().unwrap().outputs.clone())
    }
    fn set_a1_device(&mut self, device: Option<&A1Output>) -> RoutingResult<()> {
        self.mixer.lock().unwrap().a1 = device.map(|device| device.name.clone());
        Ok(())
    }
    fn levels(&mut self) -> (Option<f32>, Option<f32>) {
        self.mixer
            .lock()
            .unwrap()
            .threads
            .push(std::thread::current().id());
        (Some(0.2), Some(0.1))
    }
}
impl Drop for Fake {
    fn drop(&mut self) {
        self.mixer.lock().unwrap().dropped_on = Some(std::thread::current().id());
    }
}
fn fixture() -> (tempfile::TempDir, RoutingManager, Arc<Mutex<Mixer>>) {
    let dir = tempfile::tempdir().unwrap();
    let mixer = Arc::new(Mutex::new(Mixer::default()));
    mixer
        .lock()
        .unwrap()
        .values
        .insert("Strip[0].B2".into(), 1.0);
    mixer
        .lock()
        .unwrap()
        .values
        .insert("Strip[4].Gain".into(), -5.0);
    let manager = RoutingManager::with_remote(
        dir.path().into(),
        Box::new(Fake {
            mixer: mixer.clone(),
            edition: 2,
        }),
    );
    (dir, manager, mixer)
}
fn selection() -> SelectionChange {
    SelectionChange {
        before: RouteSelection {
            capture_id: None,
            render_id: Some("speakers".into()),
            b2_id: None,
        },
        after: RouteSelection {
            capture_id: Some("mic".into()),
            render_id: Some("aux".into()),
            b2_id: Some("b2".into()),
        },
    }
}

#[test]
fn endpoint_names_and_directions_are_unambiguous() {
    for n in [
        "Voicemeeter AUX Input (VB-Audio Voicemeeter AUX VAIO)",
        "Voicemeeter In 7",
    ] {
        assert_eq!(endpoint_role(n, false, true), EndpointRole::AuxPlayback);
    }
    for n in [
        "Voicemeeter AUX Output",
        "Voicemeeter Out B2",
        "Voicemeeter.out B2",
    ] {
        assert_eq!(endpoint_role(n, true, false), EndpointRole::B2Recording);
    }
    assert_eq!(
        endpoint_role("Voicemeeter AUX Input", true, false),
        EndpointRole::Virtual
    );
    assert_eq!(
        endpoint_role("Voicemeeter Input", false, true),
        EndpointRole::Virtual
    );
    assert_eq!(
        endpoint_role("USB Microphone", true, false),
        EndpointRole::Physical
    );
}

#[test]
fn apply_isolates_b2_and_restore_survives_a_controller_restart() {
    let (dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: true,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    assert_eq!(mixer.lock().unwrap().writes, 0);
    manager.apply(request, &plan.token, selection()).unwrap();
    assert!(manager.status().unwrap().route_ready);
    assert_eq!(mixer.lock().unwrap().values["Strip[0].B2"], 0.0);
    assert_eq!(mixer.lock().unwrap().values["Strip[4].A1"], 1.0);
    drop(manager);
    let manager = RoutingManager::with_remote(
        dir.path().into(),
        Box::new(Fake {
            mixer: mixer.clone(),
            edition: 2,
        }),
    );
    assert!(manager.status().unwrap().backup_path.is_some());
    assert_eq!(manager.restore().unwrap(), selection());
    assert_eq!(mixer.lock().unwrap().values["Strip[0].B2"], 1.0);
    assert_eq!(mixer.lock().unwrap().values["Strip[4].Gain"], -5.0);
    assert!(manager.status().unwrap().backup_path.is_none());
}

#[test]
fn stale_preview_and_wrong_edition_never_write() {
    let (_dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    mixer
        .lock()
        .unwrap()
        .values
        .insert("Strip[4].Gain".into(), -10.0);
    assert!(matches!(
        manager.apply(request, &plan.token, selection()),
        Err(RoutingError::Conflict)
    ));
    assert_eq!(mixer.lock().unwrap().writes, 0);
    let dir = tempfile::tempdir().unwrap();
    let wrong = RoutingManager::with_remote(
        dir.path().into(),
        Box::new(Fake {
            mixer: mixer.clone(),
            edition: 3,
        }),
    );
    assert!(matches!(
        wrong.preview(RoutingRequest {
            monitor: false,
            a1_device_id: None
        }),
        Err(RoutingError::WrongEdition(3))
    ));
}

#[test]
fn partial_apply_rolls_back_and_keeps_original_values() {
    let (_dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    mixer.lock().unwrap().fail_once = true;
    assert!(manager.apply(request, &plan.token, selection()).is_err());
    assert_eq!(mixer.lock().unwrap().values["Strip[0].B2"], 1.0);
    assert!(manager.status().unwrap().backup_path.is_none());
}

#[test]
fn restore_does_not_overwrite_subsequent_manual_gain_changes() {
    let (_dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    manager
        .apply(request.clone(), &plan.token, selection())
        .unwrap();
    assert!(matches!(
        manager.apply(request, &plan.token, selection()),
        Err(RoutingError::BackupActive)
    ));
    mixer
        .lock()
        .unwrap()
        .values
        .insert("Strip[4].Gain".into(), -3.0);
    let error = manager.restore().unwrap_err();
    assert!(matches!(error, RoutingError::RestoreConflict(_)));
    assert!(error.to_string().contains("Strip[4].Gain is -3"));
    let status = manager.status().unwrap();
    assert_eq!(status.restore_conflicts.len(), 1);
    assert_eq!(status.restore_conflicts[0].parameter, "Strip[4].Gain");
    assert_eq!(mixer.lock().unwrap().values["Strip[4].Gain"], -3.0);
    assert!(manager.status().unwrap().backup_path.is_some());
}

#[test]
fn restoring_leaves_later_edits_to_untouched_parameters_alone() {
    let (_dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    manager.apply(request, &plan.token, selection()).unwrap();
    // Mute was already correct before the preset and was never owned by it.
    mixer
        .lock()
        .unwrap()
        .values
        .insert("Strip[4].Mute".into(), 1.0);
    assert!(manager.status().unwrap().restore_conflicts.is_empty());
    manager.restore().unwrap();
    assert_eq!(mixer.lock().unwrap().values["Strip[4].Mute"], 1.0);
    assert_eq!(mixer.lock().unwrap().values["Strip[4].Gain"], -5.0);
}

#[test]
fn matching_recipe_creates_recovery_without_vendor_writes() {
    let (_dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: None,
    };
    for (parameter, value) in banana_aux_recipe(&request) {
        mixer.lock().unwrap().values.insert(parameter, value);
    }
    let plan = manager.preview(request.clone()).unwrap();
    manager.apply(request, &plan.token, selection()).unwrap();
    assert!(manager.status().unwrap().backup_path.is_some());
    manager.restore().unwrap();
    assert_eq!(mixer.lock().unwrap().writes, 0);
}

#[test]
fn legacy_journal_without_b2_endpoint_still_restores() {
    let (dir, manager, _) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    manager.apply(request, &plan.token, selection()).unwrap();
    let path = dir.path().join("voicemeeter-active.json");
    let mut backup: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for key in ["before", "after"] {
        backup["selection"][key]
            .as_object_mut()
            .unwrap()
            .remove("b2Id");
    }
    std::fs::write(path, serde_json::to_vec(&backup).unwrap()).unwrap();
    assert_eq!(
        manager.status().unwrap().selection.unwrap().after.b2_id,
        None
    );
    manager.restore().unwrap();
}

#[test]
fn backup_cannot_inject_vendor_parameters() {
    let (dir, manager, _) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    manager.apply(request, &plan.token, selection()).unwrap();
    let path = dir.path().join("voicemeeter-active.json");
    let mut backup: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    backup["changes"][0]["parameter"] = "Command.Shutdown".into();
    std::fs::write(path, serde_json::to_vec(&backup).unwrap()).unwrap();
    assert!(matches!(
        manager.restore(),
        Err(RoutingError::InvalidBackup(_))
    ));
}

#[test]
fn remote_refresh_levels_and_drop_stay_on_one_thread_across_callers() {
    let (_dir, manager, mixer) = fixture();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let manager = &manager;
            scope.spawn(move || {
                assert!(manager.status().unwrap().running);
            });
        }
    });
    drop(manager);
    let mixer = mixer.lock().unwrap();
    let owner = mixer.threads[0];
    assert_ne!(owner, std::thread::current().id());
    assert!(mixer.threads.iter().all(|thread| *thread == owner));
    assert_eq!(mixer.dropped_on, Some(owner));
}

#[test]
fn missing_or_changed_a1_prevents_apply_without_writes() {
    let (_dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: true,
        a1_device_id: None,
    };
    let plan = manager.preview(request.clone()).unwrap();
    mixer.lock().unwrap().a1 = Some("Speakers".into());
    assert!(matches!(
        manager.apply(request.clone(), &plan.token, selection()),
        Err(RoutingError::Conflict)
    ));
    mixer.lock().unwrap().a1 = None;
    assert!(matches!(
        manager.preview(request),
        Err(RoutingError::Verification(_))
    ));
    assert_eq!(mixer.lock().unwrap().writes, 0);
    assert!(manager.status().unwrap().backup_path.is_none());
}

#[test]
fn gui_a1_selection_is_applied_verified_and_restored() {
    let (_dir, manager, mixer) = fixture();
    let request = RoutingRequest {
        monitor: false,
        a1_device_id: Some("wdm:Speakers".into()),
    };
    let plan = manager.preview(request.clone()).unwrap();
    assert_eq!(plan.a1_device, "Speakers");
    assert_eq!(plan.a1_device_id, "wdm:Speakers");
    manager.apply(request, &plan.token, selection()).unwrap();
    assert_eq!(mixer.lock().unwrap().a1.as_deref(), Some("Speakers"));
    assert_eq!(
        manager.status().unwrap().a1_device_id.as_deref(),
        Some("wdm:Speakers")
    );
    manager.restore().unwrap();
    assert_eq!(mixer.lock().unwrap().a1.as_deref(), Some("Headphones"));
}

#[test]
fn invalid_mixer_values_never_produce_a_journal_or_ready_status() {
    let (_dir, manager, mixer) = fixture();
    for value in [f32::NAN, f32::INFINITY, 20.0] {
        mixer
            .lock()
            .unwrap()
            .values
            .insert("Strip[4].Gain".into(), value);
        assert!(!manager.status().unwrap().route_ready);
        assert!(matches!(
            manager.preview(RoutingRequest {
                monitor: false,
                a1_device_id: None
            }),
            Err(RoutingError::Verification(_))
        ));
        assert_eq!(mixer.lock().unwrap().writes, 0);
        assert!(manager.status().unwrap().backup_path.is_none());
    }
}
