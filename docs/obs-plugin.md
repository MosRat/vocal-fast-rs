# Vocal Fast OBS Studio Plugin Guide

Vocal Fast shares a single real-time voice-conversion backend (`vocal-runtime` + `vocal-session`) across two frontends:

1. **Desktop App (`vocal-fast-tauri`)** — system audio device routing (WASAPI / CPAL / optional Voicemeeter).
2. **Native OBS Studio Audio Filter (`vocal-fast-obs.dll`)** — runs in-process directly inside OBS Studio on any audio source (such as your microphone) with **zero virtual audio drivers**.

---

## Architecture Overview

```text
  Tauri Desktop App                     OBS Studio (obs64.exe)
  (WASAPI / CPAL)                       (Audio Filter: vocal-fast-obs.dll)
         │                                         │ LoadLibraryExW + vf_core_get_api (ABI v1)
         │                                         ▼
         │                              vocal_fast_core.dll (vocal-ffi)
         │                                         │
         └──────────────► vocal-session ◄──────────┘
                      (ProcessingSession, HostPort, SessionControls)
                                │
                          vocal-runtime
              (Paths, Locked TensorRT Prep, Model Catalog)
                                │
                    vocal-engine (TensorRT / DirectML / CPU)
```

### Key Safety & Design Properties

- **Zero OBS SDK build dependency**: `vocal-obs` binds `obs.dll` via Rust `raw-dylib` targeting OBS 30.0.0 ABI (`0x1E00_0000`), verified compatible with OBS 30 through OBS 33.0.3+.
- **Panic isolation**: `vocal-ffi` and `vocal-obs` are compiled with `[profile.release-plugin]` (`panic = "unwind"`), catching panics at every `extern "C"` boundary so faults never crash `obs64.exe`.
- **Real-time audio callback discipline**: `HostPort::process_planar` performs zero heap allocations, takes zero locks, and falls back immediately to bit-exact passthrough while loading, when bypassed, or on any worker error/non-finite output.
- **Allocator & logging neutrality**: Neither `vocal_fast_core.dll` nor `vocal-fast-obs.dll` installs a global allocator (`mimalloc` stays in executable binaries only) or initializes a global `tracing` subscriber; logs bridge to OBS's `blog()` via a scoped subscriber.
- **Cross-process TensorRT cache safety**: Desktop and OBS share `%LOCALAPPDATA%\vocal-fast\tensorrt-pipelines` using deterministic SHA-256 cache keys, `fs2` file locks, and atomic rename-aside publishing.

---

## One-Click Installation

### From the Vocal Fast Desktop App

1. Open **Vocal Fast** → **Audio Routing** (or **Settings** → **Audio routing**).
2. In the **OBS Studio Direct Plugin** card, confirm the auto-detected OBS target:
   - Standard OBS installs (`%ProgramData%\obs-studio\plugins\vocal-fast-obs\bin\64bit\vocal-fast-obs.dll`)
   - Portable / Scoop OBS installs (`<obs_root>\obs-plugins\64bit\vocal-fast-obs.dll`)
   - Or click **Custom Folder** to pick a custom OBS directory.
3. Click **Install to OBS Studio**. Standard installs normally succeed without UAC; if elevated permissions are required, Vocal Fast invokes a single UAC prompt via `vocal-fast.exe`.
4. Restart OBS Studio if it was already running.

### From the CLI

```powershell
# Inspect detected OBS installations and plugin status
vocal-fast obs status

# One-click install (auto-detects portable/Scoop or standard OBS)
vocal-fast obs install

# Explicit target directory or standard ProgramData
vocal-fast obs install --target programdata
vocal-fast obs install --target "D:\Scoop\apps\obs-studio\current"

# Clean manifest-tracked uninstall (never touches unrelated OBS files)
vocal-fast obs uninstall
```

---

## Using the Filter in OBS Studio

1. Right-click your Microphone source in OBS Studio → **Filters**.
2. Under **Audio Filters**, click **+** → **Vocal Fast Voice Changer**.
3. Pick a voice model from your shared Vocal Fast model library (or select **Custom file path...** to browse a `.vfr` / `.vfrm` / manifest file).
4. Adjust **Pitch Shift**, **Automatic Pitch Matching**, **Index Ratio**, **Unvoiced Protect**, **RMS Mix Rate**, or **Bypass** live — changes apply lock-free on the next inference batch without interrupting your stream.

### Audio / Video Sync & Timestamp Policy

- **Default (`Compensate Audio Timestamp` = OFF)**: Keeps `audio->timestamp` unchanged so OBS adds **0 ms** extra global audio buffering. The filter status banner displays live latency (for example `~270 ms`) and recommends adding `+270 ms` **Render Delay** on your webcam filter (or `-270 ms` **Sync Offset** on your microphone in Advanced Audio Properties).
- **Opt-in (`Compensate Audio Timestamp` = ON)**: Shifts `audio->timestamp` backward by the nominal pipeline latency. Note that OBS responds by increasing global audio buffering across all audio sources for the remainder of the OBS session.

---

## Troubleshooting

| Symptom | Cause & Resolution |
| --- | --- |
| Status banner says `Runtime unavailable` | `vocal_fast_core.dll` was moved or uninstalled. Re-run **Install to OBS Studio** (or `vocal-fast obs install`) to refresh `runtime-pointer.json`. |
| Install reports `OBS Studio is currently locking vocal-fast-obs.dll` | OBS has the plugin DLL loaded. Vocal Fast never force-kills OBS; close OBS Studio and retry installation. |
| Status banner warns about a `DirectML/TensorRT DLL conflict` | Another OBS plugin loaded a different copy of `DirectML.dll` or `tensorrt_rtx_1_7.dll` earlier during OBS startup. Check OBS's log (`Help → Log Files`) for the exact loaded module path. If you experience instability, switch the backend to `CPU` or temporarily disable the conflicting plugin. |
| Plugin does not appear in Scoop / portable OBS | Portable OBS (`portable_mode.txt`) ignores `%ProgramData%\obs-studio\plugins`. Ensure the target selector points to your portable OBS folder (`<obs_root>\obs-plugins\64bit\vocal-fast-obs.dll`). |

---

## Developer Build & Verification

```powershell
# Build plugin DLLs with panic = "unwind"
cargo build -p vocal-ffi --profile release-plugin --features directml,tensorrt-rtx
cargo build -p vocal-obs --profile release-plugin

# Run zero-allocation audio port check & session tests
cargo test -p vocal-session

# Run dynamic libloading C ABI tests against vocal_fast_core.dll
cargo test -p vocal-ffi

# Run stub obs.dll E2E tests (+ live real OBS Studio smoke test if installed)
cargo test -p vocal-obs-testhost

# Run installer unit tests
cargo test -p vocal-obs-install
```

See also [docs/obs-plugin-spike.md](obs-plugin-spike.md) for the Phase 0 empirical validation notes on `raw-dylib`, DLL search hardening, OBS timestamp buffering, and portable mode.
