use crate::{
    error::{GuiError, GuiResult},
    state::UiSnapshot,
};
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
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

    fn supersedes(&self, previous: &Self) -> bool {
        match (self, previous) {
            (Self::Preparation { payload: new, .. }, Self::Preparation { payload: old, .. }) => {
                new.operation_id == old.operation_id
                    && new.phase == old.phase
                    && new.revision > old.revision
            }
            (Self::ModelImport { payload: new, .. }, Self::ModelImport { payload: old, .. }) => {
                new.job_id == old.job_id && new.phase == old.phase && new.revision > old.revision
            }
            (
                Self::ModelDependency { payload: new, .. },
                Self::ModelDependency { payload: old, .. },
            ) => new.job_id == old.job_id && new.phase == old.phase && new.revision > old.revision,
            _ => false,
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
    draining: bool,
    queue: VecDeque<Arc<BackendEvent>>,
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
            draining: false,
            queue: VecDeque::new(),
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
        // Queue in publication order for every subscriber before any IPC call.
        // The first writer becomes the drain owner. Concurrent and reentrant
        // writers only append, so a slow channel cannot reorder another window.
        let drains = {
            let mut subscribers = self
                .channels
                .lock()
                .map_err(|_| GuiError::Internal("event channel lock poisoned".into()))?;
            let event = Arc::new(event);
            let mut drains = Vec::new();
            for sub in subscribers.iter_mut().filter(|s| Some(s.id) != exclude) {
                // Collapse adjacent updates within a progress phase. Keep
                // transitions and errors, assigning numbers only on delivery.
                if let Some(last) = sub.queue.back_mut()
                    && event.supersedes(last)
                {
                    *last = event.clone();
                } else {
                    sub.queue.push_back(event.clone());
                }
                if !sub.draining {
                    sub.draining = true;
                    drains.push((sub.id, sub.channel.clone()));
                }
            }
            drains
        };
        for (id, channel) in drains {
            loop {
                let (event, sequence) = {
                    let mut subscribers = self
                        .channels
                        .lock()
                        .map_err(|_| GuiError::Internal("event channel lock poisoned".into()))?;
                    let Some(sub) = subscribers.iter_mut().find(|s| s.id == id) else {
                        break;
                    };
                    let Some(event) = sub.queue.pop_front() else {
                        sub.draining = false;
                        break;
                    };
                    sub.sequence = sub.sequence.saturating_add(1);
                    (event, sub.sequence)
                };
                if let Err(error) =
                    channel.send(Arc::unwrap_or_clone(event).with_sequence(sequence))
                {
                    tracing::debug!(target: "vocal.gui", subscriber = id, error = %error, "removing closed event channel");
                    self.channels
                        .lock()
                        .map_err(|_| GuiError::Internal("event channel lock poisoned".into()))?
                        .retain(|s| s.id != id);
                    break;
                }
            }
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
    #[test]
    fn concurrent_publishers_preserve_sequence_even_with_a_slow_window() {
        use std::sync::{Arc, Barrier, mpsc};
        let sink = EventSink::default();
        let seq = |body: tauri::ipc::InvokeResponseBody| {
            let tauri::ipc::InvokeResponseBody::Json(j) = body else {
                panic!()
            };
            serde_json::from_str::<serde_json::Value>(&j).unwrap()["sequence"]
                .as_u64()
                .unwrap()
        };
        let gate = Arc::new(Barrier::new(2));
        let wait = gate.clone();
        sink.attach(
            "slow".into(),
            Channel::new(move |body| {
                if seq(body) == 1 {
                    wait.wait();
                    wait.wait();
                }
                Ok(())
            }),
        )
        .unwrap();
        let (tx, rx) = mpsc::channel();
        sink.attach(
            "main".into(),
            Channel::new(move |body| {
                tx.send(seq(body)).unwrap();
                Ok(())
            }),
        )
        .unwrap();
        let event = || {
            BackendEvent::boot(crate::snapshot::UiBootStatus {
                revision: 1,
                phase: crate::snapshot::BootPhase::Ready,
                message: None,
                elapsed_ms: 0,
                recoverable: false,
            })
        };
        std::thread::scope(|s| {
            let a = s.spawn(|| sink.send(event()).unwrap());
            gate.wait();
            sink.send(event()).unwrap();
            gate.wait();
            a.join().unwrap();
        });
        let delivered = rx.try_iter().collect::<Vec<_>>();
        assert_eq!(delivered, vec![1, 2]);
    }
}
