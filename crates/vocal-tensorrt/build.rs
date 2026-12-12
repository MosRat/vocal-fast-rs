#[path = "../build-support/runtime_dll.rs"]
mod runtime_dll;

mod build_support;

use std::{env, fs, path::PathBuf, process::Command, time::UNIX_EPOCH};

// Length-prefix each component so changes at input boundaries affect the cache key.
fn fingerprint_part(state: &mut u64, bytes: &[u8]) {
    for byte in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
        *state = (*state ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
    }
}

fn installed_sdk(directory: &str, markers: &[&str], variable: &str) -> PathBuf {
    let directory =
        PathBuf::from(env::var_os("ProgramFiles").expect("ProgramFiles is unset")).join(directory);
    println!("cargo:rerun-if-changed={}", directory.display());
    fs::read_dir(&directory)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| markers.iter().any(|marker| path.join(marker).is_file()))
        .max_by_key(|path| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .trim_start_matches('v')
                .split('.')
                .map(|part| part.parse::<u32>().unwrap_or(0))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| {
            panic!(
                "compatible SDK missing under {}; set {variable}",
                directory.display()
            )
        })
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../build-support/runtime_dll.rs");
    println!("cargo:rerun-if-changed=build_support.rs");
    if env::var_os("CARGO_FEATURE_NATIVE").is_none() {
        return;
    }
    for variable in [
        "TENSORRT_RTX_ROOT",
        "TRT_RTX_ROOT",
        "TENSORRT_ROOT",
        "TRT_ROOT",
        "CUDA_PATH",
        "ProgramFiles",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let r = env::var_os("TENSORRT_RTX_ROOT")
        .or_else(|| env::var_os("TRT_RTX_ROOT"))
        .or_else(|| env::var_os("TENSORRT_ROOT"))
        .or_else(|| env::var_os("TRT_ROOT"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            installed_sdk(
                "NVIDIA Corporation/TensorRT-RTX",
                &["lib/tensorrt_rtx_1_7.lib", "lib/tensorrt_rtx_1_6.lib"],
                "TENSORRT_RTX_ROOT",
            )
        });
    let c = env::var_os("CUDA_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            installed_sdk(
                "NVIDIA GPU Computing Toolkit/CUDA",
                &["bin/nvcc.exe"],
                "CUDA_PATH",
            )
        });
    // Derive both imports, the deployed DLLs and the runtime probes from the
    // headers being compiled. A stale DLL beside a newer SDK must not win.
    let version_header = r.join("include/NvInferVersion.h");
    let version = fs::read_to_string(&version_header)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", version_header.display()));
    let abi = build_support::sdk_abi(&version).expect("expected TensorRT-RTX 1.7 or 1.6 headers");
    let libraries = [
        format!("tensorrt_rtx_{abi}"),
        format!("tensorrt_onnxparser_rtx_{abi}"),
    ];
    let dlls = libraries.each_ref().map(|lib| format!("{lib}.dll"));
    for (lib, dll) in libraries.iter().zip(&dlls) {
        for input in [r.join(format!("lib/{lib}.lib")), r.join("bin").join(dll)] {
            assert!(
                input.is_file(),
                "incomplete TensorRT-RTX SDK: missing {}",
                input.display()
            );
            println!("cargo:rerun-if-changed={}", input.display());
        }
    }
    println!("cargo:rustc-env=VOCAL_TRT_RUNTIME_DLL={}", dlls[0]);
    println!("cargo:rustc-env=VOCAL_TRT_PARSER_DLL={}", dlls[1]);
    for input in [
        r.join("include"),
        c.join("include"),
        c.join("lib/x64/cudart.lib"),
        c.join("lib/x64/cufft.lib"),
        c.join("bin/nvcc.exe"),
    ] {
        println!("cargo:rerun-if-changed={}", input.display());
    }
    println!("cargo:rustc-env=VOCAL_TRT_SDK_ROOT={}", r.display());
    // Native graphs are statically linked: a nonexistent DLL's timestamp
    // cannot invalidate plans after graph fixes. Hash builder sources instead.
    let mut fingerprint = 0xcbf29ce484222325_u64;
    for file in [
        "native/bridge.h",
        "native/common.cpp",
        "native/onnx.cpp",
        "native/hubert.cpp",
        "native/rmvpe.cpp",
        "native/frontend.cpp",
        "native/plugin.cpp",
        "native/serialization.cpp",
        "native/graph/layers.h",
        "native/graph/layers.cpp",
        "native/graph/encoder.cpp",
        "native/graph/flow.cpp",
        "native/graph/decoder.cpp",
        "native/graph/build.cpp",
        "src/abi.rs",
        "src/builder.rs",
        "src/acoustic.rs",
        "src/graph.rs",
    ] {
        println!("cargo:rerun-if-changed={file}");
        fingerprint_part(&mut fingerprint, file.as_bytes());
        fingerprint_part(
            &mut fingerprint,
            &fs::read(file).expect("builder source exists"),
        );
    }
    for file in [
        version_header,
        r.join("bin").join(&dlls[0]),
        r.join("bin").join(&dlls[1]),
    ] {
        println!("cargo:rerun-if-changed={}", file.display());
        if file.extension().is_some_and(|ext| ext == "h") {
            fingerprint_part(&mut fingerprint, &fs::read(&file).unwrap_or_default());
        } else if let Ok(metadata) = fs::metadata(file) {
            fingerprint_part(&mut fingerprint, &metadata.len().to_le_bytes());
            if let Some(time) = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            {
                fingerprint_part(&mut fingerprint, &time.as_nanos().to_le_bytes());
            }
        }
    }
    println!(
        "cargo:rustc-env=VOCAL_TRT_BUILDER_FINGERPRINT={:016x}",
        fingerprint
    );
    for file in [
        "native/bridge.h",
        "native/nvtx.h",
        "native/common.cpp",
        "native/cuda.cpp",
        "native/runtime.cpp",
        "native/onnx.cpp",
        "native/hubert.cpp",
        "native/rmvpe.cpp",
        "native/frontend.cpp",
        "native/serialization.cpp",
        "native/plugin.cpp",
        "native/retrieval.cu",
        "native/retrieval_protection.cu",
        "native/pitch_matching.cu",
        "native/retrieval_block.cuh",
        "native/retrieval_kernels.cuh",
        "native/cufft_frontend.cu",
        "native/graph/layers.h",
        "native/graph/layers.cpp",
        "native/graph/encoder.cpp",
        "native/graph/flow.cpp",
        "native/graph/decoder.cpp",
        "native/graph/build.cpp",
    ] {
        println!("cargo:rerun-if-changed={file}");
    }
    println!("cargo:rustc-link-search=native={}", r.join("lib").display());
    println!(
        "cargo:rustc-link-search=native={}",
        c.join("lib/x64").display()
    );
    for lib in libraries {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cufft");
    println!("cargo:rerun-if-env-changed=VOCAL_TRT_COPY_DLLS");
    println!("cargo:rerun-if-env-changed=VOCAL_TRT_DLL_DIR");
    if target_os_is_windows() && build_support::enabled() {
        let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set"));
        build_support::deploy(&r, &c, &out_dir, &dlls);
    }
    cc::Build::new()
        .cpp(true)
        .files([
            "native/common.cpp",
            "native/cuda.cpp",
            "native/runtime.cpp",
            "native/onnx.cpp",
            "native/hubert.cpp",
            "native/rmvpe.cpp",
            "native/frontend.cpp",
            "native/serialization.cpp",
            "native/plugin.cpp",
            "native/graph/layers.cpp",
            "native/graph/encoder.cpp",
            "native/graph/flow.cpp",
            "native/graph/decoder.cpp",
            "native/graph/build.cpp",
        ])
        .include(r.join("include"))
        .include(c.join("include"))
        .flag_if_supported("/std:c++17")
        .flag_if_supported("/EHsc")
        .compile("vocal_tensorrt_native");

    // cuFFT is a CUDA translation unit rather than a TensorRT plugin. Compile
    // it with nvcc into a small static library so the Rust crate only links a
    // stable C ABI. The plan and scratch allocations are created at runtime,
    // before any CUDA graph capture begins.
    let nvcc = c.join("bin/nvcc.exe");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set"));
    let cufft_lib = out_dir.join("vocal_tensorrt_cufft.lib");
    let cl = find_msvc_cl().unwrap_or_else(|| {
        panic!("nvcc requires cl.exe; set CXX or run cargo from a VS developer shell")
    });
    let status = Command::new(&nvcc)
        .arg("-lib")
        .arg("-std=c++17")
        .arg("-ccbin")
        .arg(&cl)
        .arg("-Xcompiler=/EHsc")
        .arg("-Xcompiler=/MD")
        .arg("-I")
        .arg("native")
        .arg("-I")
        .arg(r.join("include"))
        .arg("-I")
        .arg(c.join("include"))
        .arg("native/cufft_frontend.cu")
        .arg("native/retrieval.cu")
        .arg("native/retrieval_protection.cu")
        .arg("native/pitch_matching.cu")
        .arg("-o")
        .arg(&cufft_lib)
        .status()
        .unwrap_or_else(|error| panic!("failed to launch nvcc {}: {error}", nvcc.display()));
    if !status.success() {
        panic!("nvcc failed to build cuFFT frontend ({status})");
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=vocal_tensorrt_cufft");
}

fn target_os_is_windows() -> bool {
    env::var("CARGO_CFG_TARGET_OS").is_ok_and(|value| value.eq_ignore_ascii_case("windows"))
}

fn find_msvc_cl() -> Option<PathBuf> {
    // Reuse cc-rs discovery, including CXX overrides and VS installations
    // nested under Community/Enterprise on hosted runners. nvcc must use the
    // same host compiler as the C++ bridge, rather than a guessed VS version.
    let compiler = cc::Build::new().cpp(true).get_compiler();
    let path = compiler.path();
    (compiler.is_like_msvc()
        && path
            .file_stem()
            .is_some_and(|name| name.eq_ignore_ascii_case("cl"))
        && path.is_file())
    .then(|| path.to_path_buf())
}
