use serde::Serialize;

#[derive(Debug, thiserror::Error, Serialize)]
#[serde(tag = "code", content = "message", rename_all = "snake_case")]
pub enum RoutingError {
    #[error("Voicemeeter routing is available on Windows only")]
    UnsupportedPlatform,
    #[error("Voicemeeter is not installed. Install Banana and reboot Windows, then detect again")]
    NotInstalled,
    #[error("Voicemeeter is not running. Start Banana, then detect again")]
    NotRunning,
    #[error("This preset requires Voicemeeter Banana; the running edition is {0}")]
    WrongEdition(i32),
    #[error("Voicemeeter Remote API {operation} failed with code {code}")]
    Api { operation: String, code: i32 },
    #[error("Unable to load Voicemeeter Remote API: {0}")]
    Library(String),
    #[error("Routing changed since the preview. Detect and review the changes again")]
    Conflict,
    #[error("Unable to restore routing: {0}")]
    RestoreConflict(String),
    #[error("A routing backup is already active. Restore it before applying another preset")]
    BackupActive,
    #[error("No routing backup is available")]
    NoBackup,
    #[error("Voicemeeter did not confirm the requested changes: {0}")]
    Verification(String),
    #[error("Invalid routing backup: {0}")]
    InvalidBackup(String),
    #[error("Routing storage error: {0}")]
    Storage(String),
    #[error("Routing control thread failed: {0}")]
    Worker(String),
    #[error(
        "Routing failed: {cause}. Automatic restoration also failed: {rollback}. The backup is retained"
    )]
    Rollback { cause: String, rollback: String },
}

impl From<std::io::Error> for RoutingError {
    fn from(value: std::io::Error) -> Self {
        Self::Storage(value.to_string())
    }
}
pub type RoutingResult<T> = Result<T, RoutingError>;
