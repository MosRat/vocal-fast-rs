use serde::{Deserialize, Serialize};

pub const BANANA_DOWNLOAD_URL: &str = "https://vb-audio.com/Voicemeeter/banana.htm";
pub const BANANA_MANUAL_URL: &str =
    "https://vb-audio.com/Voicemeeter/VoicemeeterBanana_UserManual.pdf";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RoutingRequest {
    pub monitor: bool,
    /// Stable ID returned by the Voicemeeter output enumerator. `None` keeps
    /// the current A1 selection and is used by older callers.
    #[serde(default)]
    pub a1_device_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum A1Driver {
    Mme,
    Wdm,
    Ks,
    Asio,
}

impl A1Driver {
    pub fn parameter_suffix(&self) -> &'static str {
        match self {
            Self::Mme => "mme",
            Self::Wdm => "wdm",
            Self::Ks => "ks",
            Self::Asio => "asio",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct A1Output {
    /// Stable within the current Voicemeeter output enumeration. The native
    /// implementation derives it from driver type and hardware ID.
    pub id: String,
    pub name: String,
    pub hardware_id: String,
    pub driver: A1Driver,
}

impl A1Output {
    pub fn is_valid(&self) -> bool {
        !self.id.trim().is_empty()
            && !self.name.trim().is_empty()
            && self.id.len() <= 2048
            && self.name.len() <= 2048
            && self.hardware_id.len() <= 4096
    }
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
    pub a1_device_id: String,
    /// Opaque compare-and-apply token, never executable vendor script.
    pub token: String,
    #[serde(skip)]
    pub(crate) a1_before: Option<A1Output>,
    #[serde(skip)]
    pub(crate) a1_target: A1Output,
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
    #[serde(default)]
    pub a1_before: Option<A1Output>,
    #[serde(default)]
    pub a1_after: Option<A1Output>,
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

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingStringConflict {
    pub parameter: String,
    pub current: Option<String>,
    pub original: Option<String>,
    pub applied: Option<String>,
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
    pub a1_device_id: Option<String>,
    pub a1_devices: Vec<A1Output>,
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
    pub restore_device_conflicts: Vec<RoutingStringConflict>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RoutingHelp {
    Download,
    Manual,
    WindowsSound,
}
