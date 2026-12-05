use std::{
    path::PathBuf,
    sync::mpsc,
    thread::{self, JoinHandle},
};

use crate::{
    RoutingError, RoutingPlan, RoutingRequest, RoutingResult, RoutingStatus, SelectionChange,
    controller::Controller,
};

type Job = Box<dyn FnOnce(&mut Controller) + Send>;
enum Message {
    Run(Job),
    Stop,
}

/// Shared control facade. All vendor calls, including login/logout, parameter
/// cache refresh and levels, execute on one dedicated thread as the SDK requires.
/// Synchronous methods should be invoked from a GUI's blocking task pool.
pub struct RoutingManager {
    sender: mpsc::Sender<Message>,
    worker: Option<JoinHandle<()>>,
}

impl RoutingManager {
    pub fn new(storage: PathBuf) -> RoutingResult<Self> {
        Self::spawn(move || Controller::new(storage))
    }

    #[cfg(test)]
    pub(crate) fn with_remote(storage: PathBuf, remote: Box<dyn crate::RemoteControl>) -> Self {
        Self::spawn(move || Controller::with_remote(storage, remote)).unwrap()
    }

    fn spawn(create: impl FnOnce() -> Controller + Send + 'static) -> RoutingResult<Self> {
        let (sender, receiver) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("vocal-routing".into())
            .spawn(move || {
                let mut controller = create();
                while let Ok(Message::Run(job)) = receiver.recv() {
                    job(&mut controller);
                }
                // Controller and Remote DLL are dropped here, before the thread ends.
            })
            .map_err(|e| RoutingError::Worker(e.to_string()))?;
        Ok(Self {
            sender,
            worker: Some(worker),
        })
    }

    fn call<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut Controller) -> RoutingResult<T> + Send + 'static,
    ) -> RoutingResult<T> {
        let (reply, result) = mpsc::sync_channel(1);
        self.sender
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
        let _ = self.sender.send(Message::Stop);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
