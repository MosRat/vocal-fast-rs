use std::{
    path::PathBuf,
    sync::{Mutex, mpsc},
    thread::{self, JoinHandle},
};

use crate::{
    RoutingError, RoutingPlan, RoutingRequest, RoutingResult, RoutingStatus, SelectionChange,
    controller::Controller,
};

type Job = Box<dyn FnOnce(&mut Controller) + Send>;
type ControllerFactory = Box<dyn FnOnce() -> Controller + Send>;

enum Message {
    Run(Job),
    Stop,
}

struct WorkerSlot {
    factory: Option<ControllerFactory>,
    sender: Option<mpsc::Sender<Message>>,
    worker: Option<JoinHandle<()>>,
}

/// Shared control facade. All vendor calls, including login/logout, parameter
/// cache refresh and levels, execute on one dedicated thread as the SDK requires.
/// The worker thread is spawned lazily on the first routing call so apps that
/// never open Voicemeeter routing incur zero idle thread overhead.
pub struct RoutingManager {
    slot: Mutex<WorkerSlot>,
}

impl RoutingManager {
    pub fn new(storage: PathBuf) -> RoutingResult<Self> {
        Ok(Self {
            slot: Mutex::new(WorkerSlot {
                factory: Some(Box::new(move || Controller::new(storage))),
                sender: None,
                worker: None,
            }),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_remote(storage: PathBuf, remote: Box<dyn crate::RemoteControl>) -> Self {
        Self {
            slot: Mutex::new(WorkerSlot {
                factory: Some(Box::new(move || Controller::with_remote(storage, remote))),
                sender: None,
                worker: None,
            }),
        }
    }

    fn sender(&self) -> RoutingResult<mpsc::Sender<Message>> {
        let mut slot = self
            .slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(sender) = &slot.sender {
            return Ok(sender.clone());
        }
        let factory = slot
            .factory
            .take()
            .ok_or_else(|| RoutingError::Worker("routing worker already stopped".into()))?;
        let (sender, receiver) = mpsc::channel();
        let factory_slot = std::sync::Arc::new(std::sync::Mutex::new(Some(factory)));
        let worker_factory = std::sync::Arc::clone(&factory_slot);
        let worker = match thread::Builder::new()
            .name("vocal-routing".into())
            .spawn(move || {
                let Some(factory) = worker_factory
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take()
                else {
                    return;
                };
                let mut controller = factory();
                while let Ok(Message::Run(job)) = receiver.recv() {
                    job(&mut controller);
                }
                // Controller and Remote DLL are dropped here, before the thread ends.
            }) {
            Ok(worker) => worker,
            Err(e) => {
                // Restore factory so a transient thread-spawn failure does not
                // permanently brick the routing manager.
                slot.factory = factory_slot
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take();
                return Err(RoutingError::Worker(e.to_string()));
            }
        };
        slot.sender = Some(sender.clone());
        slot.worker = Some(worker);
        Ok(sender)
    }

    fn call<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut Controller) -> RoutingResult<T> + Send + 'static,
    ) -> RoutingResult<T> {
        let sender = self.sender()?;
        let (reply, result) = mpsc::sync_channel(1);
        sender
            .send(Message::Run(Box::new(move |controller| {
                let _ = reply.send(work(controller));
            })))
            .map_err(|e| RoutingError::Worker(e.to_string()))?;
        result
            .recv()
            .map_err(|e| RoutingError::Worker(e.to_string()))?
    }

    pub fn status(&self) -> RoutingResult<RoutingStatus> {
        self.call(Controller::status)
    }

    /// Explicit action only; status/preview never launch an application.
    pub fn start_banana(&self) -> RoutingResult<()> {
        self.call(Controller::start_banana)
    }

    pub fn preview(&self, request: RoutingRequest) -> RoutingResult<RoutingPlan> {
        self.call(move |controller| controller.preview(request))
    }

    pub fn apply(
        &self,
        request: RoutingRequest,
        token: &str,
        selection: SelectionChange,
    ) -> RoutingResult<()> {
        let token = token.to_owned();
        self.call(move |controller| controller.apply(request, &token, selection))
    }

    pub fn restore(&self) -> RoutingResult<SelectionChange> {
        self.call(Controller::restore)
    }

    pub fn open_help(&self, help: crate::RoutingHelp) -> RoutingResult<()> {
        #[cfg(windows)]
        {
            crate::windows::open_help(help)
        }
        #[cfg(not(windows))]
        {
            let _ = help;
            Err(RoutingError::UnsupportedPlatform)
        }
    }
}

impl Drop for RoutingManager {
    fn drop(&mut self) {
        let mut slot = self
            .slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(sender) = slot.sender.take() {
            let _ = sender.send(Message::Stop);
        }
        if let Some(worker) = slot.worker.take() {
            let _ = worker.join();
        }
    }
}
