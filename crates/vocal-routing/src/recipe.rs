use crate::RoutingRequest;

/// Banana has three physical strips, VAIO (3), AUX (4), and B2 bus (4).
/// Isolate B2 from every other strip so raw voice / desktop audio cannot leak.
/// A1's physical device is owned by Voicemeeter, not this preset.
pub fn banana_aux_recipe(request: &RoutingRequest) -> Vec<(String, f32)> {
    let mut recipe: Vec<_> = (0..4).map(|i| (format!("Strip[{i}].B2"), 0.0)).collect();
    for (parameter, value) in [
        ("Strip[4].B2", 1.0),
        ("Strip[4].B1", 0.0),
        ("Strip[4].A1", if request.monitor { 1.0 } else { 0.0 }),
        ("Strip[4].A2", 0.0),
        ("Strip[4].A3", 0.0),
        ("Strip[4].Mute", 0.0),
        ("Strip[4].Solo", 0.0),
        ("Strip[4].Gain", 0.0),
        ("Bus[4].Mute", 0.0),
        ("Bus[4].Gain", 0.0),
    ] {
        recipe.push((parameter.into(), value));
    }
    // A soloed physical/VAIO strip would suppress AUX even with correct B2 routing.
    for i in 0..4 {
        recipe.push((format!("Strip[{i}].Solo"), 0.0));
    }
    recipe
}
