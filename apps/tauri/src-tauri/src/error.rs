use std::{array::TryFromSliceError, io, num::TryFromIntError};

use serde::Serialize;
use thiserror::Error;

#[derive(Clone, Debug, Error, Serialize)]
#[serde(tag = "kind", content = "details")]
#[serde(rename_all = "snake_case")]
pub enum GuiError {
    #[error("invalid GUI configuration: {0}")]
    InvalidConfig(String),
    #[error("idle configuration update failed; previous settings remain active: {0}")]
    ConfigUpdate(Box<GuiError>),
    #[error("configuration revision conflict: expected {expected}, actual {actual}")]
    ConfigConflict { expected: u64, actual: u64 },
    #[error("invalid application state for {action}: {state}")]
    InvalidState { state: String, action: String },
    #[error("model error: {0}")]
    Model(String),
    #[error("{0}")]
    ModelLibrary(vocal_runtime::model_library::LibraryError),
    #[error("engine error: {0}")]
    Engine(String),
    #[error("invalid audio input: {0}")]
    InvalidAudio(String),
    #[error("audio device error: {0}")]
    Audio(String),
    #[error(transparent)]
    AudioStartup(#[from] vocal_runtime::audio_host::AudioStartError),
    #[error("audio device discovery error: {0}")]
    AudioDiscovery(String),
    #[error("audio routing: {0}")]
    Routing(String),
    #[error("I/O error at {path}: {message}")]
    Io { path: String, message: String },
    #[error("invalid binary payload: {0}")]
    Binary(String),
    #[error("numeric value is out of range: {0}")]
    IntegerRange(String),
    #[error("internal GUI error: {0}")]
    Internal(String),
}

impl GuiError {
    pub(crate) fn idle_update(error: vocal_runtime::RuntimeError) -> Self {
        Self::idle_candidate(Self::from(error))
    }

    pub(crate) fn idle_candidate(cause: Self) -> Self {
        if matches!(cause, Self::Engine(_)) {
            Self::ConfigUpdate(Box::new(cause))
        } else {
            cause
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidConfig(_) => "invalid_config",
            Self::ConfigUpdate(_) => "config_update_failed",
            Self::ConfigConflict { .. } => "config_conflict",
            Self::InvalidState { .. } => "invalid_state",
            Self::Model(_) => "model_error",
            Self::ModelLibrary(_) => "model_library",
            Self::Engine(_) => "engine_error",
            Self::InvalidAudio(_) => "invalid_audio",
            Self::Audio(_) => "audio_error",
            Self::AudioStartup(error) => error.kind.code(),
            Self::AudioDiscovery(_) => "audio_discovery_error",
            Self::Routing(_) => "audio_routing_error",
            Self::Io { .. } => "io_error",
            Self::Binary(_) => "binary_error",
            Self::IntegerRange(_) => "integer_range",
            Self::Internal(_) => "internal_error",
        }
    }
}

impl From<vocal_runtime::RuntimeError> for GuiError {
    fn from(error: vocal_runtime::RuntimeError) -> Self {
        match error {
            vocal_runtime::RuntimeError::Config(message) => Self::InvalidConfig(message),
            vocal_runtime::RuntimeError::State { state, action } => {
                Self::InvalidState { state, action }
            }
            vocal_runtime::RuntimeError::ConfigConflict { expected, actual } => {
                Self::ConfigConflict { expected, actual }
            }
            vocal_runtime::RuntimeError::Lock => Self::Internal("runtime lock poisoned".into()),
            vocal_runtime::RuntimeError::ControlClosed(message) => Self::Internal(message),
            vocal_runtime::RuntimeError::Model(error) => Self::from(error),
            vocal_runtime::RuntimeError::Engine(error) => Self::from(error),
            vocal_runtime::RuntimeError::Types(error) => Self::InvalidAudio(error.to_string()),
            vocal_runtime::RuntimeError::Io { path, message } => Self::Io {
                path: path.display().to_string(),
                message,
            },
            vocal_runtime::RuntimeError::Json(error) => {
                Self::InvalidConfig(format!("invalid configuration JSON: {error}"))
            }
        }
    }
}

impl From<vocal_model::ModelError> for GuiError {
    fn from(error: vocal_model::ModelError) -> Self {
        match error {
            vocal_model::ModelError::Io(error) => Self::Io {
                path: String::new(),
                message: error.to_string(),
            },
            other => Self::Model(other.to_string()),
        }
    }
}

impl From<vocal_engine::EngineError> for GuiError {
    fn from(error: vocal_engine::EngineError) -> Self {
        match error {
            vocal_engine::EngineError::BackendUnavailable(message) => Self::Engine(message),
            vocal_engine::EngineError::InvalidConfig(message) => Self::InvalidConfig(message),
            vocal_engine::EngineError::InvalidInput(message) => Self::InvalidAudio(message),
            vocal_engine::EngineError::InvalidState(message) => Self::InvalidState {
                state: message,
                action: "process".into(),
            },
        }
    }
}

impl From<io::Error> for GuiError {
    fn from(error: io::Error) -> Self {
        Self::Io {
            path: String::new(),
            message: error.to_string(),
        }
    }
}

impl From<serde_json::Error> for GuiError {
    fn from(error: serde_json::Error) -> Self {
        Self::Internal(format!("JSON: {error}"))
    }
}

impl From<TryFromSliceError> for GuiError {
    fn from(error: TryFromSliceError) -> Self {
        Self::Binary(error.to_string())
    }
}

impl From<TryFromIntError> for GuiError {
    fn from(error: TryFromIntError) -> Self {
        Self::IntegerRange(error.to_string())
    }
}

impl From<tauri::Error> for GuiError {
    fn from(error: tauri::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

pub type GuiResult<T> = Result<T, GuiError>;
