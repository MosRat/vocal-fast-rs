use crate::{
    error::{GuiError, GuiResult},
    state::UiSnapshot,
};
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use tauri::ipc::Channel;

/// Event envelope sent to the frontend.
///
/// `sequence` is monotonic per subscription.  The UI can
/// detect a reconnect or a dropped event and request a full snapshot instead
/// of applying an out-of-order delta.  Keeping the sequence in the envelope
/// also leaves the payload types useful for command responses.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum BackendEvent {
    ModelDependency {
        sequence: u64,
        payload: vocal_runtime::model_library::ModelDependencyStatus,
    },
    ModelImport {
        sequence: u64,
        payload: vocal_runtime::model_library::ModelImportStatus,
    },
    Boot {
        sequence: u64,
        payload: crate::snapshot::UiBootStatus,
    },
    Snapshot {
        sequence: u64,
        payload: Box<UiSnapshot>,
    },
    Error {
        sequence: u64,
        payload: ErrorReport,
    },
    Preparation {
        sequence: u64,
        payload: crate::preparation::PreparationStatus,
    },
}

impl BackendEvent {
    pub fn model_dependency(payload: vocal_runtime::model_library::ModelDependencyStatus) -> Self {
        Self::ModelDependency {
            sequence: 0,
            payload,
        }
    }

    pub fn model_import(payload: vocal_runtime::model_library::ModelImportStatus) -> Self {
        Self::ModelImport {
            sequence: 0,
            payload,
        }
    }
    pub fn boot(payload: crate::snapshot::UiBootStatus) -> Self {
        Self::Boot {
            sequence: 0,
            payload,
        }
    }

    pub fn preparation(payload: crate::preparation::PreparationStatus) -> Self {
        Self::Preparation {
            sequence: 0,
            payload,
        }
    }

    pub fn snapshot(payload: UiSnapshot) -> Self {
        Self::Snapshot {
            sequence: 0,
            payload: Box::new(payload),
        }
    }

    pub fn error(payload: ErrorReport) -> Self {
        Self::Error {
            sequence: 0,
            payload,
        }
    }

    fn with_sequence(self, sequence: u64) -> Self {
        match self {
            Self::ModelDependency { payload, .. } => Self::ModelDependency { sequence, payload },
            Self::Boot { payload, .. } => Self::Boot { sequence, payload },
            Self::Snapshot { payload, .. } => Self::Snapshot { sequence, payload },
            Self::Error { payload, .. } => Self::Error { sequence, payload },
            Self::Preparation { payload, .. } => Self::Preparation { sequence, payload },
            Self::ModelImport { payload, .. } => Self::ModelImport { sequence, payload },
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ErrorReport {
    pub code: String,
    pub message: String,
    pub recoverable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<vocal_runtime::audio_host::AudioStartError>,
}

impl ErrorReport {
    pub fn from_error(error: &GuiError) -> Self {
        Self {
            code: error.code().into(),
            message: error.to_string(),
            recoverable: !matches!(error, GuiError::Internal(_)),
            details: match error {
                GuiError::AudioStartup(error) => Some(error.clone()),
                _ => None,
            },
        }
    }
}

struct Subscriber {
    label: String,
    id: u64,
    channel: Channel<BackendEvent>,
    sequence: u64,
}

#[derive(Default)]
pub struct EventSink {
    channels: std::sync::Mutex<Vec<Subscriber>>,
    subscriber_id: AtomicU64,
}

impl EventSink {
    pub fn attach(&self, label: String, channel: Channel<BackendEvent>) -> GuiResult<()> {
        let mut channels = self
            .channels
            .lock()
            .map_err(|_| GuiError::Internal("event channel lock poisoned".into()))?;
        channels.retain(|current| current.label != label);
        let id = self
            .subscriber_id
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        channels.push(Subscriber {
            label,
            id,
            channel,
            sequence: 0,
        });
        Ok(())
    }

    pub fn send(&self, event: BackendEvent) -> GuiResult<()> {
        self.send_except(event, None)
    }

    pub fn subscriber_id(&self, label: &str) -> Option<u64> {
        self.channels
            .lock()
            .ok()?
            .iter()
            .find(|s| s.label == label)
            .map(|s| s.id)
    }

    pub fn send_except(&self, event: BackendEvent, exclude: Option<u64>) -> GuiResult<()> {
        // Reserve only delivered sequence numbers. Otherwise a skipped
        // command echo would look like a dropped event and force a resync.
        let channels: Vec<_> = self
            .channels
            .lock()
            .map_err(|_| GuiError::Internal("event channel lock poisoned".into()))?
            .iter_mut()
            .filter(|s| Some(s.id) != exclude)
            .map(|s| {
                s.sequence = s.sequence.saturating_add(1);
                (s.label.clone(), s.id, s.channel.clone(), s.sequence)
            })
            .collect();
        let mut event = Some(event);
        let mut failed = Vec::new();
        let mut iter = channels.into_iter().peekable();
        while let Some((label, id, channel, sequence)) = iter.next() {
            let payload = if iter.peek().is_some() {
                event
                    .as_ref()
                    .expect("event present while subscribers remain")
                    .clone()
            } else {
                event.take().expect("event present for final subscriber")
            };
            if let Err(error) = channel.send(payload.with_sequence(sequence)) {
                tracing::debug!(target: "vocal.gui", subscriber = %label, error = %error, "removing closed event channel");
                failed.push((label, id));
            }
        }

        if !failed.is_empty() {
            let mut current = self
                .channels
                .lock()
                .map_err(|_| GuiError::Internal("event channel lock poisoned".into()))?;
            current.retain(|s| {
                !failed
                    .iter()
                    .any(|(failed_label, failed_id)| failed_label == &s.label && failed_id == &s.id)
            });
        }
        Ok(())
    }

    /// Publish a control-plane event without making the state mutation depend
    /// on the webview being alive. A Tauri window can disappear during a
    /// reload while the audio worker continues safely; the next subscriber
    /// receives a fresh snapshot from `subscribe`.
    pub fn publish(&self, event: BackendEvent) {
        if let Err(error) = self.send(event) {
            tracing::debug!(target: "vocal.gui", error = %error, "control event was not delivered");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_shape_contains_sequence_and_payload() {
        let value = serde_json::to_value(BackendEvent::boot(crate::snapshot::UiBootStatus {
            revision: 0,
            phase: crate::snapshot::BootPhase::Ready,
            message: None,
            elapsed_ms: 0,
            recoverable: false,
        }))
        .expect("event serialization");
        assert_eq!(value["type"], "boot");
        assert_eq!(value["sequence"], 0);
        assert!(value["payload"].is_object());
    }
}
