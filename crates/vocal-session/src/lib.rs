//! Shared device-agnostic real-time voice-conversion session.
//!
//! Used by both the desktop frontend (with physical audio devices via
//! `vocal-runtime::audio_host`) and in-process host frontends (such as the OBS
//! Studio audio filter plugin) that exchange audio directly through
//! [`HostPort`].

mod controls;
mod port;
mod session;
mod telemetry;

pub use controls::SessionControls;
pub use port::{HostPort, HostProcessReport};
pub use session::{
    BufferPolicy, EngineCompletionHook, FailureCallback, ProcessingSession, SessionError,
    SessionMetadata, SessionSpec, WorkerThreadSetup,
};
pub use telemetry::{AudioSample, AudioSampler, DirectionTelemetry, WorkerCounters};
