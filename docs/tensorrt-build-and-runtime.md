# TensorRT-RTX build and runtime deployment

The `vocal-tensorrt` build script links the TensorRT-RTX and CUDA import
libraries and, on Windows, copies the runtime DLLs next to the Cargo profile
output. This keeps `cargo run`, CLI binaries, and packaged development builds
independent of the machine-wide `PATH`.

## Default build

Install CUDA 13.4. In PowerShell 7, the setup script verifies the pinned
TensorRT-RTX 1.7.1.116 archive and sets `TENSORRT_RTX_ROOT` for this shell.
Use `-Archive <path>` with the same Windows x64 ZIP for an offline installation.

```powershell
& ./scripts/setup-tensorrt.ps1
rtk cargo build -p vocal-fast --features tensorrt-rtx
```

The default deployment directory is the profile directory discovered from
`OUT_DIR`, normally `target\debug` or `target\release`. The script copies:

- `tensorrt_rtx_1_7.dll`
- `tensorrt_onnxparser_rtx_1_7.dll`
- matching x64 `cudart` and `cuFFT` DLLs

The native VFRM graph directly uses the CUDA runtime and the cuFFT RMVPE
frontend. Serialized TensorRT-RTX plans carry their selected tactics, so the
application deployment does not copy optional CUDA compiler or math libraries.
This keeps the package aligned with the actual runtime ABI and avoids shipping
toolkit components that are only needed while developing a plan.

`cufftw` is not used by the native cuFFT C API path. `nvJitLink` and `nvfatbin`
are CUDA toolkit tooling libraries and are deliberately not copied. The same
applies to cuBLAS/cuBLASLt, NVRTC, and NVRTC-builtins; they are not direct
runtime dependencies of the packaged native path.

Cargo skips byte-identical DLLs. It compares equal-size files in 256 KiB
chunks and replaces changed files with a same-directory rename.

For local builds, Cargo also supports the 1.6 ABI. Set `TENSORRT_RTX_ROOT`
and `CUDA_PATH` to select installed SDKs. The build reads `NvInferVersion.h`
to select both import libraries, the deployed DLLs, and the runtime cache
fingerprint. Windows installers require the exact SDK in
[the native SDK manifest](../scripts/native-sdks.json). After switching SDKs,
allow the first load to generate a new plan and runtime cache.

## Deployment controls

Use these build environment variables when packaging or cross-compiling:

```powershell
$env:VOCAL_TRT_DLL_DIR = "dist\vocal-fast"
$env:VOCAL_TRT_COPY_DLLS = "1" # set to 0/false to disable copying
rtk cargo build -p vocal-fast --release --features tensorrt-rtx
```

The destination directory must be included beside the executable in the final
package. The native build still links against the SDK import libraries; the
copy step only controls runtime discovery.

The isolated Tauri workspace exposes the same feature:

```powershell
rtk cargo build --manifest-path apps/tauri/src-tauri/Cargo.toml --features tensorrt-rtx
```

This feature propagates to `vocal-engine` and `vocal-runtime`, which pulls in
the same `vocal-tensorrt` build script and DLL deployment policy.
