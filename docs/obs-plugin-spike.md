# OBS Plugin Technical Validation (Phase 0 Spike)

Date: 2026-12-05
Baseline: `main` @ `534c835` (v0.2.0)
Host environment: Windows 10/11 x64 (Build 26300), non-administrator user (`IsAdmin=False`), OBS Studio **33.0.3** (`D:\Scoop\apps\obs-studio\current\bin\64bit\obs.dll`, Scoop Portable Mode), DirectML SDK (`target/directml-sdk/package/bin/x64-win/DirectML.dll`).

All spike binaries (`core_spike.dll`, `obs_plugin_spike.dll`, `obs_harness.exe`) were built in an isolated scratch workspace outside the Git repository with `[profile.release] panic = "unwind"`.

---

## Summary of Results

| # | Hypothesis | Result | Design Impact |
| --- | --- | --- | --- |
| 1 | Rust `raw-dylib` plugin built against OBS 30.0.0 ABI (no `obs.lib` / OBS SDK) loads and runs in OBS 33.0.3 | **PASS** | Confirmed. `obs_open_module` returned `0` (`MODULE_SUCCESS`), `obs_init_module` returned `true`, `filter_audio` processed planar f32 chunks, and `catch_unwind` contained panics across FFI in release builds. |
| 2 | Thin shim loads external `core.dll` + `DirectML.dll` under hardened DLL policy without Error 126; test same-name DLL collision | **PASS (with collision confirmed)** | Clean load resolved `stage\app_dir\DirectML.dll` with zero Error 126. However, if another plugin preloads `DirectML.dll` from another directory, Windows silently reuses that module by basename. Add runtime module-path checks and warnings; note that `/DELAYLOAD` alone does not defeat Windows basename reuse. |
| 3 | Compare keeping `audio->timestamp` vs shifting `-300 ms` on a 300 ms delayed filter inside live `libobs` 33.0.3 | **RESOLVED** | Keeping timestamps triggers **0 ms** extra OBS global audio buffering. Shifting `-300 ms` triggers `adding 320 milliseconds of audio buffering` across **all** OBS audio sources until OBS restarts. Default to `keep_ts` + show suggested sync offset / webcam render delay; expose timestamp shift as an opt-in toggle. |
| 4 | Non-admin write to `%ProgramData%\obs-studio\plugins` + local OBS discovery | **PASS + CRITICAL FINDINGS** | Non-admin user created and wrote under `C:\ProgramData\obs-studio\plugins` with zero UAC. Two critical additional findings: (a) OBS requires the plugin folder name to match the DLL stem (`vocal-fast-obs\bin\64bit\vocal-fast-obs.dll`); (b) Scoop/portable OBS installs lack HKLM registry keys and ignore `%ProgramData%`, requiring portable-mode detection. |

---

## Detailed Findings

### 1. `raw-dylib` Plugin & OBS 30.0.0 → 33.0.3 ABI Compatibility

- `obs_plugin_spike.dll` imported `obs.dll` symbols solely via `#[link(name = "obs", kind = "raw-dylib")]` — no `obs.lib` or OBS SDK was required at compile/link time.
- Exported `obs_module_ver() -> u32` returning `MAKE_SEMANTIC_VERSION(30, 0, 0)` (`0x1E00_0000`) and registered `ObsSourceInfo` (`sizeof = 408` bytes matching OBS 30.0.0) via `obs_register_source_s`.
- Verified against OBS 33.0.3 source (`libobs/obs-module.c:172-178, 1058-1072`):
  - OBS only rejects plugins with `(ver & 0xFFFF0000) > LIBOBS_API_VER` (newer major/minor); older 30.0.0 plugins are accepted.
  - `obs_register_source_s` zero-initializes the host's `struct obs_source_info` and copies `size` bytes (`408 <= host sizeof`), making trailing fields added in OBS 33 (`get_dark_icon`, `get_light_icon`) cleanly default to `NULL`.
- Observed headless `libobs` 33.0.3 log:
  ```text
  [HARNESS] obs_open_module rc=0 (0=MODULE_SUCCESS)
  [OBS:300] [vocal-fast-spike] obs_module_load: plugin_ver=30.0.0 host_obs_ver=33.0.3 sizeof(ObsSourceInfo)=408
  [OBS:300] [vocal-fast-spike] catch_unwind across FFI returned: 42
  [OBS:300] [vocal-fast-spike] obs_register_source_s succeeded
  [HARNESS] obs_init_module ok=true
  [OBS:300] [vocal-fast-spike] filter_create: sr=48000Hz delay_frames=14400 shift_ts=false
  [OBS:300] [vocal-fast-spike] filter_destroy: delay_frames=14400 total_calls=10
  [OBS:300] [vocal-fast-spike] obs_module_unload complete
  ```
- Under `[profile.release] panic = "unwind"`, an intentional panic inside `core_spike.dll` was caught by `std::panic::catch_unwind` before crossing `extern "C"`, returning error sentinel `42` without aborting the host process.

### 2. External Core DLL & Same-Name DLL Collision

- Harness hardened the process search order identically to `obs64.exe`: `SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` and `SetDllDirectoryW("")`.
- `core_spike.dll` statically imported `DirectML.dll` (verified present in PE import table via live `DMLCreateDevice` call).
- **Clean run**: `obs_plugin_spike.dll` (in `stage\plugin_dir`) called `AddDllDirectory(app_dir)` + `LoadLibraryExW(app_dir\core_spike.dll, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)`. Result:
  - `LoadLibraryExW` succeeded with zero Error 126.
  - `GetModuleFileNameW(GetModuleHandleW("DirectML.dll"))` resolved to `stage\app_dir\DirectML.dll`.
- **Collision run**: When `stage\other_plugin_dir\DirectML.dll` was pre-loaded into the process before our plugin initialized, Windows bound `core_spike.dll` to:
  - `stage\other_plugin_dir\DirectML.dll` (silently ignoring `stage\app_dir\DirectML.dll`).
- **Implication**:
  - `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` is sufficient to prevent Error 126 without needing `/DELAYLOAD` for search-path resolution.
  - Because Windows reuses already-loaded DLLs by basename, `/DELAYLOAD` calling `LoadLibraryExW` on another copy of `DirectML.dll` still returns the pre-loaded module. In v1 (in-process), `vocal-ffi` should inspect `GetModuleFileNameW(GetModuleHandleW(...))` for `DirectML.dll`, `dnnl.dll`, `tensorrt_rtx_1_6.dll`, `cudart64_*.dll`, and `cufft64_*.dll`, log the exact loaded paths to OBS `blog()`, and surface a clear status warning if a module was pre-loaded from outside `runtime_dir`. Full process isolation remains Phase 8 (out-of-process host).

### 3. Audio Latency & Timestamp Behavior in `libobs` 33.0.3

- Simulated a 300 ms (14,400 frames @ 48 kHz) planar stereo filter fed 60 real-time 20 ms chunks (`960` frames each) via `obs_source_output_audio`:
  - **`shift_ts = false` (keep `audio->timestamp`)**: `buffering_log_count = 0`. OBS kept global audio buffering at 0 ms.
  - **`shift_ts = true` (`audio->timestamp -= 300_000_000`)**: OBS immediately emitted:
    ```text
    [OBS:300] adding 320 milliseconds of audio buffering, total audio buffering is now 320 milliseconds (source: TestMic)
    ```
- Confirmed in OBS 33.0.3 source (`libobs/obs-source.c:1609-1697`, `libobs/obs-audio.c:361-422`):
  - Shifting `audio->timestamp` backward by `L` inside `filter_audio` has the exact same effect as setting negative `sync_offset = -L` in OBS Advanced Audio Properties: `add_audio_buffering` permanently raises OBS global audio buffering by `ceil(L / 21.33 ms)` ticks (up to `max_buffering_ms = 960 ms`) for the lifetime of the OBS session, delaying every other audio source and audio monitoring.
- **Decision**:
  - **Default**: Keep `audio->timestamp` unchanged; display live measured latency and recommended sync settings (webcam Render Delay `+L ms` or mic Sync Offset `-L ms`) in filter properties.
  - **Optional toggle**: "Compensate audio timestamp (increases OBS global audio buffering)" for users who prefer automatic A/V alignment without manually adjusting webcam delay.

### 4. Plugin Directory Naming, OBS 32/33 Metadata, Permissions & Portable Mode

- **Non-admin permissions (`%ProgramData%\obs-studio\plugins`)**:
  - Inspected ACL on `C:\ProgramData\obs-studio`: `BUILTIN\Users:(I)(CI)(WD,AD,WEA,WA)` + `CREATOR OWNER:(I)(OI)(CI)(IO)(F)`.
  - Creating `C:\ProgramData\obs-studio\plugins\_vocal_fast_spike_perm_test` and writing files succeeded as a standard non-admin user (`IsAdmin=False`) with zero UAC. Elevation is only needed when overwriting or removing a directory previously created by an Administrator.
- **Critical directory naming rule (`libobs/obs-module.c:714-731`)**:
  - `parse_binary_from_directory` resolves `%module%` to the plugin directory name and looks for `<dir>\bin\64bit\<dir>.dll`.
  - Therefore the directory name **must match the DLL stem**:
    - Standard install: `%ProgramData%\obs-studio\plugins\vocal-fast-obs\bin\64bit\vocal-fast-obs.dll` and `data\...`
    - Portable install: `<obs_root>\obs-plugins\64bit\vocal-fast-obs.dll` and `<obs_root>\data\obs-plugins\vocal-fast-obs\...`
- **OBS 32/33 Plugin Manager metadata (`libobs/obs-module.c:101-127`)**:
  - OBS reads `data/manifest.json` (`display_name`, `id`, `version`, `os_arch`, `name`, `description`, `long_description`, `urls`) for its Plugin Manager UI. Bundle `manifest.json` alongside `data/locale/{en-US,zh-CN}.ini`.
- **Scoop & Portable Mode detection**:
  - The local OBS 33.0.3 installation (`D:\Scoop\apps\obs-studio\current`) has no `HKLM\SOFTWARE\OBS Studio` registry entry and runs in Portable Mode (`portable_mode.txt` present), which ignores `%ProgramData%\obs-studio\plugins`.
  - `vocal-obs-install` must detect Scoop (`%SCOOP%\apps\obs-studio\current`, `~/scoop/apps/obs-studio/current`, `PATH` shim resolution) in addition to HKLM registry and Steam, and check for `portable_mode.txt` / `portable_mode` to select the portable plugin layout automatically.
