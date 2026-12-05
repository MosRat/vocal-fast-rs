//! Scoped host logging bridge.
//!
//! Never initializes a global `tracing` subscriber so the DLL cannot conflict
//! with the host process or sibling plugins. Background threads run inside
//! [`HostLogger::with_scoped_tracing`].

use std::ffi::{CString, c_void};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

use crate::abi::{VfLogCallback, VfLogLevel};

#[derive(Clone)]
pub(crate) struct HostLogger {
    callback: VfLogCallback,
    user_data: usize,
}

impl HostLogger {
    pub fn new(callback: VfLogCallback, user_data: *mut c_void) -> Self {
        Self {
            callback,
            user_data: user_data as usize,
        }
    }

    pub fn log(&self, level: VfLogLevel, message: &str) {
        let Some(callback) = self.callback else {
            return;
        };
        let sanitized = message.replace('\0', " ");
        let Ok(cstr) = CString::new(sanitized) else {
            return;
        };
        unsafe {
            callback(level as i32, cstr.as_ptr(), self.user_data as *mut c_void);
        }
    }

    pub fn with_scoped_tracing<R>(&self, f: impl FnOnce() -> R) -> R {
        if self.callback.is_none() {
            return f();
        }
        let dispatch = tracing::Dispatch::new(HostTracingSubscriber {
            logger: Arc::new(self.clone()),
            next_id: AtomicU64::new(1),
        });
        tracing::dispatcher::with_default(&dispatch, f)
    }
}

struct HostTracingSubscriber {
    logger: Arc<HostLogger>,
    next_id: AtomicU64,
}

struct MessageVisitor {
    message: String,
    fields: Vec<String>,
}

impl Visit for MessageVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = value.to_owned();
        } else {
            self.fields.push(format!("{}={value}", field.name()));
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        } else {
            self.fields.push(format!("{}={value:?}", field.name()));
        }
    }
}

impl Subscriber for HostTracingSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= Level::DEBUG
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let meta = event.metadata();
        let level = match *meta.level() {
            Level::ERROR => VfLogLevel::Error,
            Level::WARN => VfLogLevel::Warn,
            Level::INFO => VfLogLevel::Info,
            Level::DEBUG | Level::TRACE => VfLogLevel::Debug,
        };
        let mut visitor = MessageVisitor {
            message: String::new(),
            fields: Vec::new(),
        };
        event.record(&mut visitor);
        let formatted = if visitor.fields.is_empty() {
            format!("[{}] {}", meta.target(), visitor.message)
        } else if visitor.message.is_empty() {
            format!("[{}] {}", meta.target(), visitor.fields.join(" "))
        } else {
            format!(
                "[{}] {} ({})",
                meta.target(),
                visitor.message,
                visitor.fields.join(", ")
            )
        };
        self.logger.log(level, &formatted);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}
