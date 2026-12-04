#[derive(Clone, Copy, Debug)]
pub struct CliConfig {
    pub default_demo_blocks: usize,
    pub default_benchmark_iterations: usize,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            default_demo_blocks: 4,
            default_benchmark_iterations: 30,
        }
    }
}

impl CliConfig {
    pub fn benchmark_iterations(self, requested: Option<usize>) -> usize {
        requested
            .filter(|iterations| *iterations > 0)
            .unwrap_or(self.default_benchmark_iterations)
    }
}

pub(crate) fn env_value<T: std::str::FromStr>(
    name: &str,
    default: T,
) -> crate::cli_error::CliResult<T> {
    match std::env::var(name) {
        Ok(text) => text
            .parse()
            .map_err(|_| format!("invalid {name}: {text}").into()),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(format!("{name}: {error}").into()),
    }
}

pub(crate) fn retrieval_ratio_from_env() -> crate::cli_error::CliResult<f32> {
    let ratio = env_value("VOCAL_INDEX_RATIO", 0.0)?;
    if !(0.0..=1.0).contains(&ratio) {
        return Err("VOCAL_INDEX_RATIO must be finite and in [0, 1]".into());
    }
    Ok(ratio)
}
