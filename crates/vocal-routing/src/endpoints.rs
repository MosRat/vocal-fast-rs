use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum EndpointRole {
    AuxPlayback,
    B2Recording,
    Virtual,
    Physical,
}

/// Friendly names changed with the new VAIO driver. Direction is essential:
/// "Input" is a Windows render endpoint, "Output" a capture endpoint.
pub fn endpoint_role(name: &str, capture: bool, render: bool) -> EndpointRole {
    let n = name.to_ascii_lowercase();
    if render && (n.contains("voicemeeter aux input") || n.contains("voicemeeter in 7")) {
        EndpointRole::AuxPlayback
    } else if capture
        && (n.contains("voicemeeter out b2")
            || n.contains("voicemeeter.out b2")
            || n.contains("voicemeeter aux output"))
    {
        EndpointRole::B2Recording
    } else if n.contains("voicemeeter")
        || n.contains("vb-audio")
        || n.contains("cable input")
        || n.contains("cable output")
    {
        EndpointRole::Virtual
    } else {
        EndpointRole::Physical
    }
}
