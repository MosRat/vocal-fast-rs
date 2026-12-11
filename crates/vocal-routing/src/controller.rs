use std::{
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

use crate::{
    A1Output, RemoteControl, RoutingConflict, RoutingDeviation, RoutingError, RoutingPlan,
    RoutingRequest, RoutingResult, RoutingStatus, RoutingStringConflict, SelectionChange,
    banana_aux_recipe,
    journal::{Journal, valid_value},
    types::Backup,
};

#[derive(Default)]
struct Session {
    remote: Option<Box<dyn RemoteControl>>,
    directory: Option<PathBuf>,
}

/// Created, used and dropped on the dedicated Remote API thread.
pub(crate) struct Controller {
    journal: Journal,
    session: Session,
}

impl Controller {
    pub(crate) fn new(storage: PathBuf) -> Self {
        Self {
            journal: Journal(storage),
            session: Session::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_remote(storage: PathBuf, remote: Box<dyn RemoteControl>) -> Self {
        Self {
            journal: Journal(storage),
            session: Session {
                remote: Some(remote),
                directory: Some("fixture".into()),
            },
        }
    }

    pub(crate) fn status(&mut self) -> RoutingResult<RoutingStatus> {
        let backup = self.journal.read()?;
        let mut status = RoutingStatus {
            supported: cfg!(windows),
            installed: false,
            running: false,
            edition: None,
            version: None,
            installation_directory: None,
            message: String::new(),
            a1_device: None,
            a1_device_id: None,
            a1_devices: Vec::new(),
            route_ready: false,
            monitor: false,
            aux_level: None,
            b2_level: None,
            backup_path: backup
                .as_ref()
                .map(|_| self.journal.path().display().to_string()),
            selection: backup.as_ref().map(|b| b.selection.clone()),
            route_changes: Vec::new(),
            restore_conflicts: Vec::new(),
            restore_device_conflicts: Vec::new(),
        };
        let result = (|| {
            let remote = connect(&mut self.session)?;
            let edition = remote.edition()?;
            status.running = true;
            status.edition = Some(edition);
            status.version = Some(remote.version()?);
            require_banana(edition)?;
            remote.refresh()?;
            status.a1_devices = remote.output_devices()?;
            let a1 = remote.a1_device_with_outputs(&status.a1_devices)?;
            status.a1_device = a1.as_ref().map(|device| device.name.clone());
            status.a1_device_id = a1.as_ref().map(|device| device.id.clone());
            status.monitor = remote.get_float("Strip[4].A1")? > 0.5;
            let request = backup
                .as_ref()
                .map(|b| b.request.clone())
                .unwrap_or(RoutingRequest {
                    monitor: status.monitor,
                    a1_device_id: None,
                });
            status.route_changes = recipe_changes(remote, &request)?;
            status.route_ready = status.route_changes.is_empty() && status.a1_device.is_some();
            if let Some(backup) = &backup {
                status.restore_conflicts = restore_conflicts(remote, backup)?;
                status.restore_device_conflicts = restore_device_conflicts_for(a1.as_ref(), backup);
            }
            (status.aux_level, status.b2_level) = remote.levels();
            status.message = if status.a1_device.is_none() {
                "Select a physical output for A1 in this setup so its audio engine can run".into()
            } else if status.route_ready {
                "Banana AUX is isolated and routed to B2".into()
            } else if backup.is_some() {
                "Banana settings differ from the saved connection; review the affected parameters below".into()
            } else {
                "Banana is ready for routing configuration".into()
            };
            Ok::<_, RoutingError>(())
        })();
        status.installed = self.session.directory.is_some();
        status.installation_directory = self
            .session
            .directory
            .as_ref()
            .map(|p| p.display().to_string());
        if let Err(error) = result {
            status.route_ready = false;
            status.message = error.to_string();
        }
        Ok(status)
    }

    pub(crate) fn start_banana(&mut self) -> RoutingResult<()> {
        let remote = connect(&mut self.session)?;
        match remote.edition() {
            Ok(2) => remote.show_banana(),
            Ok(other) => Err(RoutingError::WrongEdition(other)),
            Err(RoutingError::NotRunning) => {
                remote.start_banana()?;
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    match remote.edition() {
                        Ok(2) => return Ok(()),
                        Ok(other) => return Err(RoutingError::WrongEdition(other)),
                        Err(RoutingError::NotRunning) if Instant::now() < deadline => {
                            thread::sleep(Duration::from_millis(50));
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn preview(&mut self, request: RoutingRequest) -> RoutingResult<RoutingPlan> {
        build_plan(connect(&mut self.session)?, request)
    }

    pub(crate) fn apply(
        &mut self,
        request: RoutingRequest,
        token: &str,
        selection: SelectionChange,
    ) -> RoutingResult<()> {
        if self.journal.read()?.is_some() {
            return Err(RoutingError::BackupActive);
        }
        let remote = connect(&mut self.session)?;
        let plan = build_plan(remote, request.clone())?;
        if plan.token != token {
            return Err(RoutingError::Conflict);
        }
        let a1_before = plan.a1_before.clone();
        let a1_after = plan.a1_target.clone();
        let backup = Backup {
            schema_version: 2,
            edition: 2,
            request,
            changes: plan.changes,
            selection,
            a1_before,
            a1_after: Some(a1_after),
        };
        self.journal.write(&backup)?; // Durable journal precedes the first vendor write.
        let values = changed_parameters(&backup)
            .map(|c| (c.parameter.clone(), c.after))
            .collect::<Vec<_>>();
        let a1_changed = !same_a1(backup.a1_before.as_ref(), backup.a1_after.as_ref());
        let applied = (|| {
            if a1_changed {
                remote.set_a1_device(backup.a1_after.as_ref())?;
                confirm_a1(remote, backup.a1_after.as_ref())?;
            }
            if !values.is_empty() {
                remote.set_floats(&values)?;
                confirm(remote, &values)?;
            }
            Ok::<_, RoutingError>(())
        })();
        if let Err(error) = applied {
            if let Err(rollback) = restore_remote(remote, &backup) {
                return Err(RoutingError::Rollback {
                    cause: error.to_string(),
                    rollback: rollback.to_string(),
                });
            }
            self.journal.remove()?;
            return Err(error);
        }
        tracing::info!(target: "vocal.routing", parameters = values.len(), monitor = backup.request.monitor, "applied Banana AUX to B2 routing");
        Ok(())
    }

    pub(crate) fn restore(&mut self) -> RoutingResult<SelectionChange> {
        let backup = self.journal.read()?.ok_or(RoutingError::NoBackup)?;
        restore_remote(connect(&mut self.session)?, &backup)?;
        self.journal.remove()?;
        tracing::info!(target: "vocal.routing", "restored previous Banana routing");
        Ok(backup.selection)
    }
}

fn connect(session: &mut Session) -> RoutingResult<&mut (dyn RemoteControl + 'static)> {
    if session.remote.is_none() {
        #[cfg(windows)]
        {
            let directory =
                crate::windows::installation_directory().ok_or(RoutingError::NotInstalled)?;
            session.directory = Some(directory.clone());
            session.remote = Some(Box::new(crate::windows::VoicemeeterRemote::load(
                &directory,
            )?));
        }
        #[cfg(not(windows))]
        {
            return Err(RoutingError::UnsupportedPlatform);
        }
    }
    Ok(session.remote.as_deref_mut().expect("connected remote"))
}

fn require_banana(edition: i32) -> RoutingResult<()> {
    if edition == 2 {
        Ok(())
    } else {
        Err(RoutingError::WrongEdition(edition))
    }
}

fn build_plan(
    remote: &mut dyn RemoteControl,
    request: RoutingRequest,
) -> RoutingResult<RoutingPlan> {
    let edition = remote.edition()?;
    require_banana(edition)?;
    remote.refresh()?;
    let outputs = remote.output_devices()?;
    let a1_before = remote.a1_device_with_outputs(&outputs)?;
    let a1_target = request
        .a1_device_id
        .as_deref()
        .map(|id| {
            outputs
                .iter()
                .find(|device| device.id == id)
                .cloned()
                .ok_or_else(|| {
                    RoutingError::Verification(
                        "The selected A1 output is no longer available; refresh devices".into(),
                    )
                })
        })
        .transpose()?
        .or(a1_before.clone())
        .ok_or_else(|| {
            RoutingError::Verification(
                "Choose a physical output for A1 before reviewing the connection".into(),
            )
        })?;
    let mut changes = Vec::new();
    for (parameter, after) in banana_aux_recipe(&request) {
        let before = remote.get_float(&parameter)?;
        if !valid_value(&parameter, before) {
            return Err(RoutingError::Verification(format!(
                "{parameter} has invalid value {before}"
            )));
        }
        changes.push(crate::ParameterChange {
            parameter,
            before,
            after,
        });
    }
    let token = serde_json::to_string(&(edition, &request, &a1_before, &a1_target, &changes))
        .map_err(|e| RoutingError::Storage(e.to_string()))?;
    Ok(RoutingPlan {
        request,
        changes,
        a1_device: a1_target.name.clone(),
        a1_device_id: a1_target.id.clone(),
        token,
        a1_before,
        a1_target,
    })
}

fn recipe_changes(
    remote: &mut dyn RemoteControl,
    request: &RoutingRequest,
) -> RoutingResult<Vec<RoutingDeviation>> {
    let mut changes = Vec::new();
    for (p, value) in banana_aux_recipe(request) {
        let actual = remote.get_float(&p)?;
        if !actual.is_finite() || (actual - value).abs() > 0.0001 {
            changes.push(RoutingDeviation {
                parameter: p,
                current: actual.is_finite().then_some(actual),
                expected: value,
            });
        }
    }
    Ok(changes)
}

fn confirm(remote: &mut dyn RemoteControl, values: &[(String, f32)]) -> RoutingResult<()> {
    let start = Instant::now();
    loop {
        remote.refresh()?;
        let mut mismatch = None;
        for (parameter, expected) in values {
            let actual = remote.get_float(parameter)?;
            if !actual.is_finite() || (actual - expected).abs() > 0.0001 {
                mismatch = Some(parameter.clone());
                break;
            }
        }
        match mismatch {
            None => return Ok(()),
            Some(parameter) if start.elapsed() >= Duration::from_millis(1_500) => {
                return Err(RoutingError::Verification(parameter));
            }
            _ => thread::sleep(Duration::from_millis(20)),
        }
    }
}

fn confirm_a1(remote: &mut dyn RemoteControl, expected: Option<&A1Output>) -> RoutingResult<()> {
    let start = Instant::now();
    loop {
        remote.refresh()?;
        let actual = remote.a1_device()?;
        if same_a1(actual.as_ref(), expected) {
            return Ok(());
        }
        if start.elapsed() >= Duration::from_millis(1_500) {
            return Err(RoutingError::Verification(
                "Bus[0].device (A1 output)".into(),
            ));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn same_a1(left: Option<&A1Output>, right: Option<&A1Output>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.id == right.id
                || (left.driver == right.driver && left.name.eq_ignore_ascii_case(&right.name))
        }
        _ => false,
    }
}

fn restore_remote(remote: &mut dyn RemoteControl, backup: &Backup) -> RoutingResult<()> {
    require_banana(remote.edition()?)?;
    remote.refresh()?;
    if let Some(conflict) = restore_conflicts(remote, backup)?.first() {
        return Err(RoutingError::RestoreConflict(conflict.to_string()));
    }
    if let Some(conflict) = restore_device_conflicts(remote, backup)?.first() {
        return Err(RoutingError::RestoreConflict(format!(
            "{} currently resolves to {}; return it to the original or applied device before restoring",
            conflict.parameter,
            conflict.current.as_deref().unwrap_or("none")
        )));
    }
    let values = changed_parameters(backup)
        .map(|c| (c.parameter.clone(), c.before))
        .collect::<Vec<_>>();
    if !same_a1(backup.a1_before.as_ref(), backup.a1_after.as_ref()) {
        remote.set_a1_device(backup.a1_before.as_ref())?;
        confirm_a1(remote, backup.a1_before.as_ref())?;
    }
    if !values.is_empty() {
        remote.set_floats(&values)?;
        confirm(remote, &values)?;
    }
    Ok(())
}

/// The full recipe is journaled for schema validation, but only parameters
/// changed by this transaction are owned and restored. Later edits to already
/// correct settings belong to the user and must not be overwritten.
fn changed_parameters(backup: &Backup) -> impl Iterator<Item = &crate::ParameterChange> {
    backup.changes.iter().filter(|c| c.before != c.after)
}

fn restore_conflicts(
    remote: &mut dyn RemoteControl,
    backup: &Backup,
) -> RoutingResult<Vec<RoutingConflict>> {
    let mut conflicts = Vec::new();
    for c in changed_parameters(backup) {
        let actual = remote.get_float(&c.parameter)?;
        // A partial delivery or already restored value is recoverable. Later
        // manual edits must be resolved explicitly instead of overwritten.
        if !actual.is_finite()
            || ((actual - c.after).abs() > 0.0001 && (actual - c.before).abs() > 0.0001)
        {
            conflicts.push(RoutingConflict {
                parameter: c.parameter.clone(),
                current: actual.is_finite().then_some(actual),
                original: c.before,
                applied: c.after,
            });
        }
    }
    Ok(conflicts)
}

fn restore_device_conflicts(
    remote: &mut dyn RemoteControl,
    backup: &Backup,
) -> RoutingResult<Vec<RoutingStringConflict>> {
    if same_a1(backup.a1_before.as_ref(), backup.a1_after.as_ref()) {
        return Ok(Vec::new());
    }
    let current = remote.a1_device()?;
    Ok(restore_device_conflicts_for(current.as_ref(), backup))
}

fn restore_device_conflicts_for(
    current: Option<&A1Output>,
    backup: &Backup,
) -> Vec<RoutingStringConflict> {
    if same_a1(backup.a1_before.as_ref(), backup.a1_after.as_ref()) {
        return Vec::new();
    }
    if same_a1(current, backup.a1_before.as_ref()) || same_a1(current, backup.a1_after.as_ref()) {
        return Vec::new();
    }
    vec![RoutingStringConflict {
        parameter: "Bus[0].device".into(),
        current: current.map(|device| device.name.clone()),
        original: backup.a1_before.as_ref().map(|device| device.name.clone()),
        applied: backup.a1_after.as_ref().map(|device| device.name.clone()),
    }]
}
