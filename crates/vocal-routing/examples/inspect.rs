//! Read-only diagnostic; never launches Voicemeeter or applies a preset.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let storage = std::env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vocal-routing-inspect"));
    let manager = vocal_routing::RoutingManager::new(storage)?;
    println!("{}", serde_json::to_string_pretty(&manager.status()?)?);
    Ok(())
}
