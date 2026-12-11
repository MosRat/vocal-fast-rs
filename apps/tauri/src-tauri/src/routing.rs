//! Presentation adapter: Windows endpoints stay in the existing audio catalog;
//! external mixer configuration belongs to vocal-routing and is shared by all
//! inference backends. Backend revisions guard endpoint selection transactions.
use crate::{
    error::{GuiError, GuiResult},
    state::{AppState, UiSnapshot},
};
use serde::{Deserialize, Serialize};
use tauri::{Manager, State};
use vocal_routing::{
    EndpointRole, RouteSelection, RoutingHelp, RoutingManager, RoutingPlan, RoutingRequest,
    RoutingStatus, SelectionChange, endpoint_role,
};
use vocal_runtime::audio_host::AudioDeviceCatalog;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingView {
    status: RoutingStatus,
    devices: AudioDeviceCatalog,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingApplied {
    snapshot: UiSnapshot,
    view: RoutingView,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ApplyRequest {
    route: RoutingRequest,
    token: String,
    capture_id: String,
    render_id: String,
    b2_id: String,
    expected_revision: u64,
}

fn routing_error(error: vocal_routing::RoutingError) -> GuiError {
    tracing::warn!(target: "vocal.routing", %error, "routing operation failed");
    GuiError::Routing(error.to_string())
}

fn view(state: &AppState, manager: &RoutingManager) -> GuiResult<RoutingView> {
    Ok(RoutingView {
        status: manager.status().map_err(routing_error)?,
        devices: state.list_audio_devices()?,
    })
}

#[tauri::command]
pub async fn routing_status(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> GuiResult<RoutingView> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || view(&state, &app.state::<RoutingManager>()))
        .await
        .map_err(|e| GuiError::Internal(e.to_string()))?
}

/// Lightweight monitoring avoids enumerating Windows endpoints on every tick.
#[tauri::command]
pub async fn routing_mixer_status(app: tauri::AppHandle) -> GuiResult<RoutingStatus> {
    tauri::async_runtime::spawn_blocking(move || {
        app.state::<RoutingManager>()
            .status()
            .map_err(routing_error)
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[tauri::command]
pub async fn routing_start_banana(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    expected_revision: u64,
) -> GuiResult<RoutingView> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let manager = app.state::<RoutingManager>();
        state.with_idle_routing(expected_revision, "routing_start_banana", |_, _| {
            manager.start_banana().map_err(routing_error)
        })?;
        view(&state, &manager)
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[tauri::command]
pub async fn routing_preview(
    app: tauri::AppHandle,
    request: RoutingRequest,
) -> GuiResult<RoutingPlan> {
    tauri::async_runtime::spawn_blocking(move || {
        app.state::<RoutingManager>()
            .preview(request)
            .map_err(routing_error)
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[tauri::command]
pub async fn routing_apply(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    request: ApplyRequest,
) -> GuiResult<RoutingApplied> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let manager = app.state::<RoutingManager>();
        let devices = state.with_idle_routing(
            request.expected_revision,
            "routing_apply",
            |runtime, config| {
                let devices = state.list_audio_devices()?;
                validate_endpoints(&devices, &request)?;
                let before = RouteSelection {
                    capture_id: config.device.input_device.clone(),
                    render_id: config.device.output_device.clone(),
                    b2_id: None,
                };
                let after = RouteSelection {
                    capture_id: Some(request.capture_id.clone()),
                    render_id: Some(request.render_id.clone()),
                    b2_id: Some(request.b2_id.clone()),
                };
                let mut next = config.clone();
                next.device.input_device = after.capture_id.clone();
                next.device.output_device = after.render_id.clone();
                // Journal and apply the mixer before saving app endpoints: a
                // crash between these steps leaves a complete recovery record.
                manager
                    .apply(
                        request.route,
                        &request.token,
                        SelectionChange { before, after },
                    )
                    .map_err(routing_error)?;
                if let Err(error) = runtime.update_config(next, request.expected_revision) {
                    if let Err(rollback) = manager.restore() {
                        return Err(GuiError::Routing(format!(
                            "Saving device selections failed: {error}; restoring Banana also failed: {rollback}. The recovery record is retained"
                        )));
                    }
                    return Err(error.into());
                }
                Ok(devices)
            },
        )?;
        Ok(RoutingApplied {
            snapshot: state.snapshot()?,
            view: RoutingView {
                status: manager.status().map_err(routing_error)?,
                devices,
            },
        })
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[tauri::command]
pub async fn routing_restore(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    expected_revision: u64,
) -> GuiResult<RoutingApplied> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let manager = app.state::<RoutingManager>();
        state.with_idle_routing(expected_revision, "routing_restore", |runtime, config| {
            let status = manager.status().map_err(routing_error)?;
            // Diagnose known mixer conflicts before persisting app selections.
            // The controller checks again immediately before vendor writes.
            if let Some(conflict) = status.restore_conflicts.first() {
                return Err(routing_error(vocal_routing::RoutingError::RestoreConflict(
                    conflict.to_string(),
                )));
            }
            let selection = status
                .selection
                .ok_or_else(|| routing_error(vocal_routing::RoutingError::NoBackup))?;
            let current = RouteSelection {
                capture_id: config.device.input_device.clone(),
                render_id: config.device.output_device.clone(),
                // B2 is a target-app endpoint, outside GuiConfig. Only compare
                // the app's capture/render choices when guarding restoration.
                b2_id: None,
            };
            let same_app_selection = |candidate: &RouteSelection| {
                current.capture_id == candidate.capture_id
                    && current.render_id == candidate.render_id
            };
            if !same_app_selection(&selection.after) && !same_app_selection(&selection.before) {
                return Err(routing_error(vocal_routing::RoutingError::Conflict));
            }
            let mut next = config.clone();
            next.device.input_device = selection.before.capture_id;
            next.device.output_device = selection.before.render_id;
            runtime.update_config(next, expected_revision)?;
            if let Err(error) = manager.restore() {
                rollback_config(runtime, config, error.to_string())?;
                return Err(routing_error(error));
            }
            Ok(())
        })?;
        Ok(RoutingApplied {
            snapshot: state.snapshot()?,
            view: view(&state, &manager)?,
        })
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

fn rollback_config(
    runtime: &vocal_runtime::RuntimeContext,
    previous: crate::config::GuiConfig,
    cause: String,
) -> GuiResult<()> {
    let revision = runtime.snapshot()?.config_revision;
    runtime
        .update_config(previous, revision)
        .map_err(|rollback| {
            GuiError::Routing(format!(
                "{cause}; restoring app device selections failed: {rollback}"
            ))
        })?;
    Ok(())
}

fn validate_endpoints(devices: &AudioDeviceCatalog, request: &ApplyRequest) -> GuiResult<()> {
    let require = |id: &str, role: EndpointRole, capture: bool| {
        devices.devices.iter().any(|d| {
            d.id == id
                && (if capture { d.input } else { d.output })
                && endpoint_role(&d.name, d.input, d.output) == role
        })
    };
    if !require(&request.capture_id, EndpointRole::Physical, true) {
        return Err(GuiError::InvalidConfig(
            "Select an available physical microphone for vocal-fast".into(),
        ));
    }
    if !require(&request.render_id, EndpointRole::AuxPlayback, false)
        || !require(&request.b2_id, EndpointRole::B2Recording, true)
    {
        return Err(GuiError::InvalidConfig("Voicemeeter AUX / B2 devices are unavailable. Install Banana, reboot, then refresh devices".into()));
    }
    Ok(())
}

#[tauri::command]
pub async fn routing_open_help(app: tauri::AppHandle, help: RoutingHelp) -> GuiResult<()> {
    tauri::async_runtime::spawn_blocking(move || {
        app.state::<RoutingManager>()
            .open_help(help)
            .map_err(routing_error)
    })
    .await
    .map_err(|e| GuiError::Internal(e.to_string()))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use vocal_runtime::audio_host::AudioDeviceInfo;

    fn device(id: &str, name: &str, input: bool, output: bool) -> AudioDeviceInfo {
        AudioDeviceInfo {
            id: id.into(),
            name: name.into(),
            input,
            output,
            default_input: false,
            default_output: false,
            sample_rate: Some(48_000),
            channels: Some(2),
        }
    }

    #[test]
    fn routing_ipc_requires_real_capture_aux_render_and_b2_capture() {
        let mut devices = AudioDeviceCatalog {
            host: "fixture".into(),
            devices: vec![
                device("mic", "USB Microphone", true, false),
                device("aux", "Voicemeeter In 7", false, true),
                device("b2", "Voicemeeter.out B2", true, false),
            ],
        };
        let mut request = ApplyRequest {
            route: RoutingRequest {
                monitor: false,
                a1_device_id: None,
            },
            token: "fixture".into(),
            capture_id: "mic".into(),
            render_id: "aux".into(),
            b2_id: "b2".into(),
            expected_revision: 0,
        };
        assert!(validate_endpoints(&devices, &request).is_ok());
        request.capture_id = "b2".into();
        assert!(validate_endpoints(&devices, &request).is_err());
        request.capture_id = "mic".into();
        devices.devices[1].output = false;
        assert!(validate_endpoints(&devices, &request).is_err());
        devices.devices[1].output = true;
        devices.devices.pop();
        assert!(validate_endpoints(&devices, &request).is_err());
    }
}
