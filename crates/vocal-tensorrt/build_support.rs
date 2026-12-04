//! Build-time deployment helpers for the Windows TensorRT-RTX runtime.

use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

const TRT_DLLS: &[&str] = &["tensorrt_rtx_1_6.dll", "tensorrt_onnxparser_rtx_1_6.dll"];

// Keep this list to the CUDA libraries used directly by the native VFRM
// runtime. TensorRT-RTX plans contain their compiled tactics and do not need
// the CUDA toolkit's optional compiler/math DLLs at application startup.
// Entries are optional so a build can still use a CUDA installation with a
// minor DLL naming change; the runtime reports an error when a required path
// is actually unavailable.
const CUDA_DLL_PATTERNS: &[&str] = &["cudart64_*.dll", "cufft64_*.dll"];

pub fn enabled() -> bool {
    env::var("VOCAL_TRT_COPY_DLLS")
        .ok()
        .and_then(|value| match value.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" => Some(false),
            "1" | "true" | "on" | "yes" => Some(true),
            _ => None,
        })
        .unwrap_or(true)
}

pub fn deploy(tensorrt_root: &Path, cuda_root: &Path, out_dir: &Path) {
    let profile = profile_output_dir(out_dir);
    let destinations = match env::var_os("VOCAL_TRT_DLL_DIR") {
        Some(directory) => vec![PathBuf::from(directory)],
        None => vec![
            profile.clone(),
            profile.join("deps"),
            profile.join("examples"),
        ],
    };
    let cuda_dirs = [cuda_root.join("bin/x64"), cuda_root.join("bin")];
    let mut libraries = BTreeMap::new();
    for name in TRT_DLLS {
        libraries.insert((*name).to_owned(), tensorrt_root.join("bin").join(name));
    }
    for pattern in CUDA_DLL_PATTERNS {
        for directory in &cuda_dirs {
            for source in matching_dlls(directory, pattern) {
                let name = source
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_ascii_lowercase();
                libraries.entry(name).or_insert(source);
            }
        }
    }
    for destination in &destinations {
        fs::create_dir_all(destination).expect("create native runtime directory");
    }
    for source in libraries.values() {
        println!("cargo:rerun-if-changed={}", source.display());
        for directory in &destinations {
            copy_runtime(source, directory).unwrap_or_else(|error| {
                panic!(
                    "failed to deploy {} to {}: {error}",
                    source.display(),
                    directory.display()
                )
            });
        }
    }
    println!(
        "cargo:warning=TensorRT runtime DLLs deployed to {}",
        destinations[0].display()
    );
}

fn profile_output_dir(out_dir: &Path) -> PathBuf {
    out_dir
        .ancestors()
        .find(|ancestor| ancestor.file_name().is_some_and(|name| name == "build"))
        .and_then(std::path::Path::parent)
        .expect("OUT_DIR should be under the Cargo profile's build directory")
        .to_owned()
}

fn matching_dlls(directory: &Path, pattern: &str) -> Vec<PathBuf> {
    let Some(prefix) = pattern.strip_suffix("*.dll") else {
        return directory
            .join(pattern)
            .is_file()
            .then(|| directory.join(pattern))
            .into_iter()
            .collect();
    };
    let Ok(entries) = fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut matches: Vec<_> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with(prefix) && name.ends_with(".dll"))
        })
        .collect();
    matches.sort();
    matches
}

fn copy_runtime(source: &Path, directory: &Path) -> io::Result<()> {
    let target = directory.join(source.file_name().expect("runtime DLL file name"));
    let mut input = fs::File::open(source)?;
    if let Ok(mut existing) = fs::File::open(&target)
        && input.metadata()?.len() == existing.metadata()?.len()
    {
        // An SDK update can replace a DLL with a different binary of the same size.
        let mut left = vec![0u8; 256 * 1024];
        let mut right = vec![0u8; left.len()];
        loop {
            let read = input.read(&mut left)?;
            if read == 0 {
                return Ok(());
            }
            existing.read_exact(&mut right[..read])?;
            if left[..read] != right[..read] {
                break;
            }
        }
    }
    // A same-directory rename publishes the entire file at once even if a
    // parallel Cargo build reads it or a previous deployment was interrupted.
    let temp = target.with_extension(format!("{}.tmp", std::process::id()));
    let result = fs::copy(source, &temp).and_then(|_| fs::rename(&temp, &target));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}
