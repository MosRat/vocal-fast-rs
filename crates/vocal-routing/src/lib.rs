//! Audio routing is a control-plane operation, independent of inference and
//! audio callbacks. The Remote DLL is loaded from the installed Voicemeeter;
//! no vendor runtime or driver is redistributed with this crate.

mod controller;
mod endpoints;
mod error;
mod journal;
mod manager;
mod recipe;
mod remote;
mod types;
#[cfg(windows)]
mod windows;

pub use endpoints::{EndpointRole, endpoint_role};
pub use error::{RoutingError, RoutingResult};
pub use manager::RoutingManager;
pub use recipe::banana_aux_recipe;
pub use remote::RemoteControl;
pub use types::*;

#[cfg(test)]
mod tests;
