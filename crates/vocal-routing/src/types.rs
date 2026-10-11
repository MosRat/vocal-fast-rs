use serde::{Deserialize, Serialize};

pub const BANANA_DOWNLOAD_URL: &str = "https://vb-audio.com/Voicemeeter/banana.htm";
pub const BANANA_MANUAL_URL: &str =
    "https://vb-audio.com/Voicemeeter/VoicemeeterBanana_UserManual.pdf";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RoutingRequest {
    pub monitor: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ParameterChange {
    pub parameter: String,
    pub before: f32,
    pub after: f32,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingPlan {
    pub request: RoutingRequest,
    pub changes: Vec<ParameterChange>,
    pub a1_device: String,
    /// Opaque compare-and-apply token, never executable vendor script.
    pub token: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RouteSelection {
    pub capture_id: Option<String>,
    pub render_id: Option<String>,
    /// The recording endpoint that receives Banana B2. This is kept in the
    /// recovery record so a restarted GUI can show the exact target app
    /// microphone instead of falling back to a generic label.
    #[serde(default)]
    pub b2_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SelectionChange {
    pub before: RouteSelection,
    pub after: RouteSelection,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct Backup {
    pub schema_version: u32,
    pub edition: i32,
    pub request: RoutingRequest,
    pub changes: Vec<ParameterChange>,
    pub selection: SelectionChange,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingConflict {
    pub parameter: String,
    /// None means the mixer returned a non-finite value.
    pub current: Option<f32>,
    pub original: f32,
    pub applied: f32,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingDeviation {
    pub parameter: String,
    pub current: Option<f32>,
    pub expected: f32,
}

impl std::fmt::Display for RoutingConflict {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} is {}; return it to {} (original) or {} (applied), then retry restoration",
            self.parameter,
            self.current
                .map_or_else(|| "invalid".into(), |value| value.to_string()),
            self.original,
            self.applied,
        )
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingStatus {
    pub supported: bool,
    pub installed: bool,
    pub running: bool,
    pub edition: Option<i32>,
    pub version: Option<String>,
    pub installation_directory: Option<String>,
    pub message: String,
    pub a1_device: Option<String>,
    pub route_ready: bool,
    pub monitor: bool,
    pub aux_level: Option<f32>,
    pub b2_level: Option<f32>,
    pub backup_path: Option<String>,
    pub selection: Option<SelectionChange>,
    /// Current values that differ from the connection recipe.
    pub route_changes: Vec<RoutingDeviation>,
    /// Manual edits to values owned by an active recovery record.
    pub restore_conflicts: Vec<RoutingConflict>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RoutingHelp {
    Download,
    Manual,
    WindowsSound,
}
