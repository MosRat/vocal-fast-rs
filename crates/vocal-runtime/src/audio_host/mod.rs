//! Device discovery and native WASAPI/CPAL duplex graphs for runtime controllers.
mod error;
use crate::RuntimeConfig;
use cpal::traits::{DeviceTrait, HostTrait};
pub use error::{AudioStartContext, AudioStartError, AudioStartFailure};
use serde::Serialize;
use std::{collections::BTreeMap, sync::Arc};
use vocal_audio::cpal_backend::{
    CpalDuplexStream, build_duplex_formats_profiled, recommended_host,
};
#[cfg(windows)]
use vocal_audio::wasapi_backend::WasapiStream;
use vocal_audio::{AudioClock, StreamConfig, StreamIo, StreamQueueConfig, StreamStatus, WorkerIo};
use vocal_types::AudioFormat;

/// A device graph selected by the control plane. Windows uses the native
/// `IAudioClient3` graph with default or explicitly selected endpoints. CPAL is
/// a reported fallback. The worker receives native-format rings, not clients.
pub enum AudioStream {
    Cpal(CpalDuplexStream),
    #[cfg(windows)]
    Wasapi(WasapiStream),
}

impl AudioStream {
    pub fn latency(&self) -> Option<vocal_audio::AudioLatencySnapshot> {
        match self {
            Self::Cpal(stream) => stream.latency(),
            #[cfg(windows)]
            Self::Wasapi(stream) => stream.latency(),
        }
    }

    pub fn status(&self) -> StreamStatus {
        match self {
            Self::Cpal(stream) => stream.status(),
            #[cfg(windows)]
            Self::Wasapi(stream) => stream.status(),
        }
    }

    pub fn take_errors(&self) -> Vec<String> {
        match self {
            Self::Cpal(stream) => stream.take_errors(),
            #[cfg(windows)]
            Self::Wasapi(stream) => stream.take_errors(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub input: bool,
    pub output: bool,
    pub default_input: bool,
    pub default_output: bool,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceCatalog {
    pub host: String,
    pub devices: Vec<AudioDeviceInfo>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioRouteInfo {
    pub backend: &'static str,
    pub fallback_reason: Option<String>,
    pub capture_format: AudioFormat,
    pub render_format: AudioFormat,
    pub processing_format: AudioFormat,
    pub conversion_delay_micros: u64,
    pub processing_batch_frames: usize,
    pub playback_prefill_micros: u64,
}

pub struct OpenedAudioGraph {
    pub stream: AudioStream,
    pub worker: WorkerIo,
    pub input_name: String,
    pub output_name: String,
    pub route: AudioRouteInfo,
}

pub fn enumerate_devices() -> Result<AudioDeviceCatalog, String> {
    let host = recommended_host();
    let default_input = host
        .default_input_device()
        .and_then(|device| device.id().ok())
        .map(|id| id.to_string());
    let default_output = host
        .default_output_device()
        .and_then(|device| device.id().ok())
        .map(|id| id.to_string());
    let mut devices = BTreeMap::<String, AudioDeviceInfo>::new();

    for device in host.devices().map_err(|error| error.to_string())? {
        let Ok(id) = device.id() else {
            continue;
        };
        let Ok(description) = device.description() else {
            continue;
        };
        let id = id.to_string();
        let name = description.name().to_owned();
        let entry = devices
            .entry(id.clone())
            .or_insert_with(|| AudioDeviceInfo {
                id: id.clone(),
                name: name.clone(),
                input: false,
                output: false,
                default_input: default_input.as_deref() == Some(id.as_str()),
                default_output: default_output.as_deref() == Some(id.as_str()),
                sample_rate: None,
                channels: None,
            });
        if let Ok(config) = device.default_input_config() {
            entry.input = true;
            entry.sample_rate.get_or_insert(config.sample_rate());
            entry.channels.get_or_insert(config.channels());
        }
        if let Ok(config) = device.default_output_config() {
            entry.output = true;
            entry.sample_rate.get_or_insert(config.sample_rate());
            entry.channels.get_or_insert(config.channels());
        }
    }
    Ok(AudioDeviceCatalog {
        host: format!("{:?}", host.id()),
        devices: devices.into_values().collect(),
    })
}

pub fn open_audio_stream(
    config: &RuntimeConfig,
    stream_config: StreamConfig,
    queues: StreamQueueConfig,
    report: Arc<dyn Fn(String) + Send + Sync>,
) -> Result<OpenedAudioGraph, AudioStartError> {
    #[cfg(windows)]
    let fallback_reason = {
        let native = (|| {
            let endpoint_id = |value: Option<&str>| -> Result<Option<String>, String> {
                value
                    .map(|value| {
                        let id: cpal::DeviceId = value
                            .parse()
                            .map_err(|error| format!("invalid audio device ID: {error}"))?;
                        if id.host() != cpal::HostId::Wasapi {
                            return Err("selected device uses a different audio host".into());
                        }
                        Ok(id.id().to_owned())
                    })
                    .transpose()
            };
            WasapiStream::open_devices_profiled(
                stream_config,
                queues,
                AudioClock::new(),
                endpoint_id(config.device.input_device.as_deref())?,
                endpoint_id(config.device.output_device.as_deref())?,
            )
            .map_err(AudioStartError::native)
        })();
        match native {
            Ok((stream, worker_io)) => {
                let host = recommended_host();
                let input_name = select_device(&host, config.device.input_device.as_deref(), true)
                    .ok()
                    .and_then(|device| device.description().ok())
                    .map(|description| description.name().to_owned())
                    .unwrap_or_else(|| "Default input".into());
                let output_name =
                    select_device(&host, config.device.output_device.as_deref(), false)
                        .ok()
                        .and_then(|device| device.description().ok())
                        .map(|description| description.name().to_owned())
                        .unwrap_or_else(|| "Default output".into());
                let route = AudioRouteInfo {
                    backend: "nativeWasapi",
                    fallback_reason: None,
                    capture_format: worker_io.input.config().format,
                    render_format: worker_io.output.config().format,
                    processing_format: config.input_format,
                    conversion_delay_micros: 0,
                    processing_batch_frames: 0,
                    playback_prefill_micros: 0,
                };
                return Ok(OpenedAudioGraph {
                    stream: AudioStream::Wasapi(stream),
                    worker: worker_io,
                    input_name,
                    output_name,
                    route,
                });
            }
            Err(mut error) => {
                describe_audio_error(config, &mut error);
                if !error.allows_fallback() {
                    return Err(error);
                }
                // Keep the portable adapter as an explicit runtime
                // fallback for drivers that do not expose a compatible
                // shared mix format or IAudioClient3 period range.
                tracing::warn!(
                    target: "vocal.runtime.audio",
                    error = %error,
                    "native WASAPI unavailable; falling back to cpal"
                );
                Some(error)
            }
        }
    };
    #[cfg(not(windows))]
    let fallback_reason: Option<AudioStartError> = None;

    open_cpal_stream(
        config,
        stream_config,
        queues,
        report,
        fallback_reason.as_ref().map(ToString::to_string),
    )
    .map_err(|mut error| {
        describe_audio_error(config, &mut error);
        if let Some(reason) = fallback_reason {
            error
                .context
                .technical_details
                .extend(reason.context.technical_details);
        }
        error
    })
}

fn describe_audio_error(config: &RuntimeConfig, error: &mut AudioStartError) {
    let capture = match error.context.direction.as_deref() {
        Some("capture") => true,
        Some("render") => false,
        _ => return,
    };
    let selected = if capture {
        config.device.input_device.as_deref()
    } else {
        config.device.output_device.as_deref()
    };
    if error.context.device_id.is_none() {
        error.context.device_id = selected.map(str::to_owned);
    }
    if error.context.device_name.is_some() {
        return;
    }
    error.context.device_name = select_device(&recommended_host(), selected, capture)
        .ok()
        .and_then(|device| device.description().ok())
        .map(|description| description.name().to_owned());
}

fn open_cpal_stream(
    config: &RuntimeConfig,
    stream_config: StreamConfig,
    queues: StreamQueueConfig,
    report: Arc<dyn Fn(String) + Send + Sync>,
    fallback_reason: Option<String>,
) -> Result<OpenedAudioGraph, AudioStartError> {
    let host = recommended_host();
    let input =
        select_device(&host, config.device.input_device.as_deref(), true).map_err(|detail| {
            AudioStartError::unavailable("capture", config.device.input_device.as_deref(), detail)
        })?;
    let output =
        select_device(&host, config.device.output_device.as_deref(), false).map_err(|detail| {
            AudioStartError::unavailable("render", config.device.output_device.as_deref(), detail)
        })?;
    let input_name = input
        .description()
        .map_err(|error| error.to_string())?
        .name()
        .to_owned();
    let output_name = output
        .description()
        .map_err(|error| error.to_string())?
        .name()
        .to_owned();
    let input_default = input.default_input_config().map_err(|error| {
        AudioStartError::cpal(vocal_audio::cpal_backend::CpalError::InputConfig(error))
    })?;
    let output_default = output.default_output_config().map_err(|error| {
        AudioStartError::cpal(vocal_audio::cpal_backend::CpalError::OutputConfig(error))
    })?;
    let capture = stream_config
        .for_endpoint(AudioFormat {
            sample_rate: input_default.sample_rate(),
            channels: input_default.channels(),
        })
        .map_err(|error| error.to_string())?;
    let render = stream_config
        .for_endpoint(AudioFormat {
            sample_rate: output_default.sample_rate(),
            channels: output_default.channels(),
        })
        .map_err(|error| error.to_string())?;
    let io = StreamIo::new_duplex(capture, render, queues).map_err(|error| error.to_string())?;
    let (device_io, worker_io) = io.split();
    let callback_report = Arc::clone(&report);
    let (stream, worker_io) = build_duplex_formats_profiled(
        &input,
        &output,
        capture,
        render,
        device_io,
        worker_io,
        AudioClock::new(),
        move |error| callback_report(error.to_string()),
    )
    .map_err(|error| {
        let mut error = AudioStartError::cpal(error);
        let device = match error.context.direction.as_deref() {
            Some("capture") => Some((&input_name, &config.device.input_device)),
            Some("render") => Some((&output_name, &config.device.output_device)),
            _ => None,
        };
        if let Some((name, id)) = device {
            error.context.device_name = Some(name.clone());
            error.context.device_id = id.clone();
        }
        error
    })?;
    Ok(OpenedAudioGraph {
        stream: AudioStream::Cpal(stream),
        worker: worker_io,
        input_name,
        output_name,
        route: AudioRouteInfo {
            backend: "cpal",
            fallback_reason,
            capture_format: capture.format,
            render_format: render.format,
            processing_format: config.input_format,
            conversion_delay_micros: 0,
            processing_batch_frames: 0,
            playback_prefill_micros: 0,
        },
    })
}

fn select_device(
    host: &cpal::Host,
    requested: Option<&str>,
    input: bool,
) -> Result<cpal::Device, String> {
    if let Some(requested) = requested {
        let id = requested
            .parse::<cpal::DeviceId>()
            .map_err(|error| format!("invalid audio device id '{requested}': {error}"))?;
        return host.device_by_id(&id).ok_or_else(|| {
            format!(
                "{} device '{requested}' was not found",
                if input { "input" } else { "output" }
            )
        });
    }
    if input {
        host.default_input_device()
            .ok_or_else(|| "no default input device is available".into())
    } else {
        host.default_output_device()
            .ok_or_else(|| "no default output device is available".into())
    }
}
