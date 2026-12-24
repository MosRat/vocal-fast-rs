use tauri::{State, WebviewWindow, ipc::Channel};
use vocal_types::AudioFormat;

use crate::{
    config::GuiConfig,
    error::GuiResult,
    events::BackendEvent,
    state::{AppState, UiSnapshot},
    tensorrt::PrepareTensorRtRequest,
};

#[tauri::command]
pub fn get_boot_status(state: State<'_, AppState>) -> GuiResult<crate::snapshot::UiBootStatus> {
    state.boot_status()
}

#[tauri::command]
pub fn get_startup_resources(
    state: State<'_, AppState>,
) -> Option<crate::startup::StartupResources> {
    state.startup_resources()
}

#[tauri::command]
pub fn subscribe_boot(
    state: State<'_, AppState>,
    window_label: String,
    channel: Channel<BackendEvent>,
) -> GuiResult<crate::snapshot::UiBootStatus> {
    state.attach_boot_channel(window_label, channel)
}

#[tauri::command]
pub async fn restore_saved_model(
    state: State<'_, AppState>,
    window: WebviewWindow,
    expected_revision: u64,
) -> GuiResult<UiSnapshot> {
    if window.label() != "main" || !window.is_visible()? {
        return Err(crate::error::GuiError::InvalidState {
            state: "main_window_not_visible".into(),
            action: "restore_saved_model".into(),
        });
    }
    let state = state.for_window(window.label());
    let reporter = state.clone();
    match tauri::async_runtime::spawn_blocking(move || state.restore_saved_model(expected_revision))
        .await
    {
        Ok(result) => result,
        Err(error) => {
            let error = crate::error::GuiError::Internal(error.to_string());
            reporter.report(&error);
            Err(error)
        }
    }
}

#[tauri::command]
pub async fn list_processing_backends(
    refresh: Option<bool>,
) -> GuiResult<vocal_runtime::ProcessingBackendCatalog> {
    let refresh = refresh.unwrap_or(false);
    tauri::async_runtime::spawn_blocking(move || {
        if refresh {
            vocal_runtime::refresh_processing_backends()
        } else {
            vocal_runtime::detect_processing_backends()
        }
    })
    .await
    .map_err(|error| crate::error::GuiError::Internal(error.to_string()))
}

#[tauri::command]
pub async fn list_audio_devices(
    state: State<'_, AppState>,
) -> GuiResult<vocal_runtime::audio_host::AudioDeviceCatalog> {
    run_blocking(state.inner().clone(), |state| state.list_audio_devices()).await
}

#[tauri::command]
pub async fn inspect_model_artifact(
    path: String,
) -> GuiResult<vocal_model::ModelArtifactInspection> {
    tauri::async_runtime::spawn_blocking(move || {
        vocal_model::inspect_model_artifact(path).map_err(crate::error::GuiError::from)
    })
    .await
    .map_err(|error| crate::error::GuiError::Internal(error.to_string()))?
}

#[tauri::command]
pub async fn list_models(
    state: State<'_, AppState>,
    path: String,
) -> GuiResult<crate::state::ModelCatalog> {
    run_blocking(state.inner().clone(), move |state| {
        state.scan_model_directory(path)
    })
    .await
}

/// Open the platform folder picker without blocking the Tauri command thread.
/// The Windows implementation uses the native common-controls dialog; other
/// targets return a structured error so the web preview can keep using the
/// path field directly.
#[tauri::command]
pub async fn pick_model_directory() -> GuiResult<Option<String>> {
    tauri::async_runtime::spawn_blocking(|| {
        #[cfg(windows)]
        {
            Ok(rfd::FileDialog::new()
                .set_title("Choose model library")
                .pick_folder()
                .map(|path| path.to_string_lossy().into_owned()))
        }
        #[cfg(not(windows))]
        {
            Err(crate::error::GuiError::Internal(
                "native model directory picker is only available on Windows".into(),
            ))
        }
    })
    .await
    .map_err(|error| crate::error::GuiError::Internal(error.to_string()))?
}

#[tauri::command]
pub async fn get_snapshot(state: State<'_, AppState>) -> GuiResult<UiSnapshot> {
    run_blocking(state.inner().clone(), |state| state.snapshot()).await
}

#[tauri::command]
pub async fn subscribe(
    state: State<'_, AppState>,
    window_label: String,
    channel: Channel<BackendEvent>,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.inner().clone(), move |state| {
        state.attach_channel(window_label, channel)
    })
    .await
}

#[tauri::command]
pub fn subscribe_preparation(
    state: State<'_, AppState>,
    window_label: String,
    channel: Channel<BackendEvent>,
) -> GuiResult<crate::preparation::PreparationStatus> {
    state.attach_preparation_channel(window_label, channel)
}

#[tauri::command]
pub async fn update_config(
    window: WebviewWindow,
    state: State<'_, AppState>,
    config: GuiConfig,
    expected_revision: u64,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), move |state| {
        state.update_config(config, expected_revision)
    })
    .await
}

#[tauri::command]
pub async fn update_live_conversion(
    window: WebviewWindow,
    state: State<'_, AppState>,
    conversion: vocal_types::ConversionConfig,
    expected_revision: u64,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), move |state| {
        state.update_live_conversion(conversion, expected_revision)
    })
    .await
}

#[tauri::command]
pub async fn recalibrate_pitch(window: WebviewWindow, state: State<'_, AppState>) -> GuiResult<()> {
    run_blocking(state.for_window(window.label()), move |state| {
        state.recalibrate_pitch()
    })
    .await
}

#[tauri::command]
pub async fn prepare_tensorrt_pipeline(
    window: WebviewWindow,
    state: State<'_, AppState>,
    request: PrepareTensorRtRequest,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), move |state| {
        state.prepare_tensorrt_pipeline(request)
    })
    .await
}

#[tauri::command]
pub async fn load_model(
    window: WebviewWindow,
    state: State<'_, AppState>,
    path: String,
    selection: Option<vocal_runtime::ModelBackendSelection>,
) -> GuiResult<UiSnapshot> {
    let state = state.for_window(window.label());
    let reporter = state.clone();
    match tauri::async_runtime::spawn_blocking(move || match selection {
        Some(selection) => state.load_model_with_backend(path, Some(selection)),
        None => state.load_model(path),
    })
    .await
    {
        Ok(result) => result,
        Err(error) => {
            let error = crate::error::GuiError::Internal(error.to_string());
            reporter.report(&error);
            Err(error)
        }
    }
}

#[tauri::command]
pub async fn unload_model(
    window: WebviewWindow,
    state: State<'_, AppState>,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), |state| {
        state.unload_model()
    })
    .await
}

#[tauri::command]
pub async fn start_session(
    window: WebviewWindow,
    state: State<'_, AppState>,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), |state| state.start()).await
}

#[tauri::command]
pub async fn stop_session(
    window: WebviewWindow,
    state: State<'_, AppState>,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), |state| state.stop()).await
}

#[tauri::command]
pub async fn clear_error(
    window: WebviewWindow,
    state: State<'_, AppState>,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), |state| {
        state.clear_error()
    })
    .await
}

#[tauri::command]
pub async fn process_block(
    window: WebviewWindow,
    state: State<'_, AppState>,
    samples: Vec<f32>,
    sample_rate: u32,
    channels: u16,
    sequence: u64,
) -> GuiResult<UiSnapshot> {
    run_blocking(state.for_window(window.label()), move |state| {
        state.process(
            samples,
            AudioFormat {
                sample_rate,
                channels,
            },
            sequence,
        )
    })
    .await
}

/// Open the debug build's native WebView inspector on an explicit user action.
#[tauri::command]
pub async fn open_devtools(window: WebviewWindow) -> GuiResult<()> {
    #[cfg(debug_assertions)]
    {
        harden_webview_impl(&window).await?;
        window.open_devtools();
        Ok(())
    }
    #[cfg(not(debug_assertions))]
    {
        let _ = window;
        Err(crate::error::GuiError::InvalidState {
            state: "release_build".into(),
            action: "open_devtools".into(),
        })
    }
}

/// Disable browser-owned context menus and accelerator keys while keeping the
/// WebView inspector enabled for the explicit diagnostics command.
#[tauri::command]
pub async fn harden_webview(window: WebviewWindow) -> GuiResult<()> {
    harden_webview_impl(&window).await
}

async fn harden_webview_impl(window: &WebviewWindow) -> GuiResult<()> {
    #[cfg(windows)]
    {
        use webview2_com::Microsoft::Web::WebView2::Win32::ICoreWebView2Settings3;
        use windows_core::Interface;

        let (completed, mut completion) = tauri::async_runtime::channel(1);
        window.with_webview(move |webview| {
            let result = (|| -> Result<(), String> {
                let core = unsafe { webview.controller().CoreWebView2() }
                    .map_err(|error| error.to_string())?;
                let settings = unsafe { core.Settings() }.map_err(|error| error.to_string())?;
                unsafe {
                    settings
                        .SetAreDefaultContextMenusEnabled(false)
                        .map_err(|error| error.to_string())?;
                    let settings3 = settings
                        .cast::<ICoreWebView2Settings3>()
                        .map_err(|error| error.to_string())?;
                    settings3
                        .SetAreBrowserAcceleratorKeysEnabled(false)
                        .map_err(|error| error.to_string())?;
                }
                Ok(())
            })();
            let _ = completed.try_send(result);
        })?;
        completion
            .recv()
            .await
            .ok_or_else(|| {
                crate::error::GuiError::Internal(
                    "WebView2 closed before configuration completed".into(),
                )
            })?
            .map_err(|error| {
                crate::error::GuiError::Internal(format!(
                    "failed to configure WebView2 interaction policy: {error}"
                ))
            })?;
    }
    #[cfg(not(windows))]
    let _ = window;
    Ok(())
}

/// Execute filesystem, device and lifecycle operations away from Tauri's
/// command executor. The helper owns the same AppState handle as the caller,
/// so every failure still enters the central error/event path exactly once.
async fn run_blocking<T, F>(state: AppState, operation: F) -> GuiResult<T>
where
    T: Send + 'static,
    F: FnOnce(&AppState) -> GuiResult<T> + Send + 'static,
{
    let reporter = state.clone();
    let result = match tauri::async_runtime::spawn_blocking(move || operation(&state)).await {
        Ok(result) => result,
        Err(error) => {
            let error = crate::error::GuiError::Internal(error.to_string());
            reporter.report(&error);
            return Err(error);
        }
    };
    if let Err(error) = &result {
        reporter.report(error);
    }
    result
}
