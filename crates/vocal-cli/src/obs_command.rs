use std::path::PathBuf;

use vocal_obs_install::{
    InstallSource, InstallTarget, ObsInstallError, discover_local_install_source,
    inspect_obs_plugin_status, install_obs_plugin, run_elevated_helper, uninstall_obs_plugin,
};
use vocal_runtime::DataPaths;

use crate::cli_error::{CliError, CliResult};

#[derive(Default)]
struct ObsCliArgs {
    target: InstallTarget,
    runtime_dir: Option<PathBuf>,
    plugin_dll: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    json: bool,
    allow_elevate: bool,
}

pub fn run(subcommand: &str, args: &[String]) -> CliResult<()> {
    let parsed = parse_args(args)?;
    let data_root = Some(DataPaths::resolve().root().to_path_buf());
    let source = resolve_source(&parsed, data_root);

    match subcommand {
        "status" => {
            let status = inspect_obs_plugin_status(source.as_ref(), &parsed.target);
            if parsed.json {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else {
                println!(
                    "OBS plugin installed: {} (available v{}, installed {})",
                    status.installed,
                    status.available_version,
                    status.installed_version.as_deref().unwrap_or("none")
                );
                println!("Target: {}", status.active_target.label);
                println!(
                    "Plugin DLL: {}",
                    status.active_target.plugin_dll_path.display()
                );
                println!(
                    "Plugin Data: {}",
                    status.active_target.plugin_data_dir.display()
                );
                println!("OBS running: {}", status.obs_running);
                println!(
                    "Runtime core present: {} (bundle ready: {})",
                    status.runtime_core_present, status.plugin_bundle_present
                );
                if status.needs_upgrade {
                    println!("Upgrade recommended: run `vocal-fast obs install`");
                }
                for issue in &status.issues {
                    println!("Notice: {issue}");
                }
                println!("Detected OBS targets ({}):", status.installations.len());
                for install in &status.installations {
                    println!(
                        "  - {} -> {}",
                        install.label,
                        install.plugin_dll_path.display()
                    );
                }
            }
            Ok(())
        }
        "install" => {
            let source = source.ok_or_else(|| {
                CliError::Message(
                    "could not locate vocal-fast-obs.dll / vocal_fast_core.dll; build with `cargo build -p vocal-ffi -p vocal-obs --profile release-plugin` or pass --runtime-dir / --plugin-dll / --data-dir"
                        .into(),
                )
            })?;
            match install_obs_plugin(&source, &parsed.target) {
                Ok(outcome) => {
                    if parsed.json {
                        println!("{}", serde_json::to_string_pretty(&outcome)?);
                    } else {
                        println!(
                            "Installed Vocal Fast OBS plugin v{} to {}",
                            outcome.plugin_version,
                            outcome.installed_dll.display()
                        );
                        println!("Runtime directory: {}", outcome.runtime_dir.display());
                        if outcome.obs_restart_required {
                            println!(
                                "OBS Studio is running — restart OBS to load the updated plugin."
                            );
                        }
                    }
                    Ok(())
                }
                Err(ObsInstallError::PermissionDenied { .. }) if parsed.allow_elevate => {
                    elevate_self("install", args)?;
                    if parsed.json {
                        println!(r#"{{"elevated":true}}"#);
                    } else {
                        println!("Launched elevated OBS plugin installer (UAC).");
                    }
                    Ok(())
                }
                Err(err) => Err(CliError::Message(err.to_string())),
            }
        }
        "uninstall" => match uninstall_obs_plugin(&parsed.target) {
            Ok(outcome) => {
                if parsed.json {
                    println!("{}", serde_json::to_string_pretty(&outcome)?);
                } else {
                    println!(
                        "Removed {} OBS plugin file(s) from {}",
                        outcome.removed_files,
                        outcome.target_dll.display()
                    );
                    if outcome.obs_restart_required {
                        println!("OBS Studio is running — restart OBS to finish unloading.");
                    }
                }
                Ok(())
            }
            Err(ObsInstallError::PermissionDenied { .. }) if parsed.allow_elevate => {
                elevate_self("uninstall", args)?;
                if parsed.json {
                    println!(r#"{{"elevated":true}}"#);
                } else {
                    println!("Launched elevated OBS plugin uninstaller (UAC).");
                }
                Ok(())
            }
            Err(err) => Err(CliError::Message(err.to_string())),
        },
        other => Err(CliError::Message(format!(
            "unknown obs subcommand '{other}'"
        ))),
    }
}

fn parse_args(args: &[String]) -> CliResult<ObsCliArgs> {
    let mut parsed = ObsCliArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => parsed.json = true,
            "--elevate" => parsed.allow_elevate = true,
            "--no-elevate" => parsed.allow_elevate = false,
            "--target" => {
                let value = next_arg(args, &mut i, "--target")?;
                parsed.target = match value.as_str() {
                    "auto" => InstallTarget::Auto,
                    "programdata" | "standard" => InstallTarget::ProgramData,
                    other => InstallTarget::Directory(PathBuf::from(other)),
                };
            }
            "--runtime-dir" => {
                parsed.runtime_dir = Some(PathBuf::from(next_arg(args, &mut i, "--runtime-dir")?));
            }
            "--plugin-dll" => {
                parsed.plugin_dll = Some(PathBuf::from(next_arg(args, &mut i, "--plugin-dll")?));
            }
            "--data-dir" => {
                parsed.data_dir = Some(PathBuf::from(next_arg(args, &mut i, "--data-dir")?));
            }
            other => {
                return Err(CliError::Message(format!("unknown obs option '{other}'")));
            }
        }
        i += 1;
    }
    Ok(parsed)
}

fn next_arg(args: &[String], index: &mut usize, flag: &str) -> CliResult<String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| CliError::Message(format!("missing value for {flag}")))
}

fn resolve_source(parsed: &ObsCliArgs, data_root: Option<PathBuf>) -> Option<InstallSource> {
    if let (Some(dll), Some(data_dir), Some(runtime_dir)) = (
        parsed.plugin_dll.clone(),
        parsed.data_dir.clone(),
        parsed.runtime_dir.clone(),
    ) {
        return Some(InstallSource {
            plugin_dll: dll,
            data_dir,
            runtime_dir,
            data_root,
            plugin_version: env!("CARGO_PKG_VERSION").to_owned(),
        });
    }
    let mut discovered = discover_local_install_source(parsed.runtime_dir.clone(), data_root)?;
    if let Some(dll) = parsed.plugin_dll.clone() {
        discovered.plugin_dll = dll;
    }
    if let Some(data_dir) = parsed.data_dir.clone() {
        discovered.data_dir = data_dir;
    }
    Some(discovered)
}

fn elevate_self(subcommand: &str, original_args: &[String]) -> CliResult<()> {
    let exe = std::env::current_exe().map_err(|e| CliError::Message(e.to_string()))?;
    let mut forwarded = vec!["obs".to_owned(), subcommand.to_owned()];
    for arg in original_args {
        if arg != "--elevate" {
            forwarded.push(arg.clone());
        }
    }
    forwarded.push("--no-elevate".to_owned());
    run_elevated_helper(&exe, &forwarded).map_err(|e| CliError::Message(e.to_string()))
}
