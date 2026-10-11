# Voicemeeter Banana virtual microphone

Studio's **Audio routing** page and Settings' audio card include **Virtual
microphone setup → Set up**. The assistant works with CPU, DirectML and
TensorRT-RTX. Audio still uses the existing WASAPI/CPAL streaming path.

## Connection

```text
physical microphone → vocal-fast capture → selected inference backend
                                            ↓
chat/game microphone ← Banana B2 ← Banana AUX ← vocal-fast render
                                      ↓ optional
                                 A1 headphones
```

1. Open the official Banana download page from the assistant. Install as
   administrator, restart Windows, then click **Detect devices**. Existing
   installations are detected through the installer registry or the standard
   installation directory. The assistant can start Banana or show it if running.
2. Start Banana from the assistant. The assistant enumerates physical output
   devices and configures **Hardware Out → A1** without requiring a switch to
   the Banana panel. A1 drives the mixer's audio clock even when monitoring is
   disabled. Changing it can briefly interrupt monitoring; headphones are
   recommended for monitoring.
3. Select the physical microphone, **Voicemeeter AUX Input** playback endpoint,
   and **Voicemeeter Out B2** recording endpoint in the assistant. New VAIO
   drivers may label AUX playback **Voicemeeter In 7** and B2 capture
   **Voicemeeter.out B2**; older drivers use **Voicemeeter AUX Output** for B2.
   Device direction is checked as well as the name. Renamed endpoints may need
   their default friendly names restored before the preset can identify them.
4. Review the A1 selection and routing changes, choose whether to monitor on A1,
   and click **Apply connection**. The original A1 device is saved for restore.
   The assistant saves vocal-fast's microphone/output choices and configures
   Banana AUX → B2. Load a voice model and start a stream in Studio.
5. In Discord, a game, OBS or another target app, select the displayed B2 device
   as its microphone. The assistant opens Windows Sound settings for inspection;
   individual apps choose their own microphones. Keep other apps' playback away
   from AUX if B2 should contain only the converted voice.

The preset disables B2 sends from strips 0–3, clears Solo on all strips, enables
AUX → B2, sets AUX and B2 gain to 0 dB, and unmutes them. AUX sends to B1/A2/A3
are disabled; AUX → A1 follows the monitoring checkbox. The selected A1 device
and existing mixer EQ/DSP are preserved in the recovery record. If the converted
voice has an unexpected effect, inspect AUX/B2's existing EQ and processing in
Banana.

The open guide refreshes AUX input/B2 output peak snapshots automatically.
**Refresh devices and route** also reloads Windows endpoints after a device
change. Silence while the vocal-fast stream is stopped is normal. A nonzero B2
level confirms signal in the mixer; the target app's input meter confirms its
selection. Keep Windows **Listen to this device** off when monitoring through
A1 to avoid hearing two copies. The streaming backend selects/resamples audio
formats automatically on Start; the guide does not change driver buffer sizes.

## Architecture and lifetime

`vocal-routing` owns endpoint-name classification, the Banana preset, installed
Remote DLL binding, recovery journal and controller. It does not depend on an
inference backend or perform audio processing. The Windows implementation uses
the installed `VoicemeeterRemote64.dll` (or the 32-bit DLL for a 32-bit process),
with its DLL dependency search restricted to the installation directory/System32.
Banana's edition ID is 2; its x64 launch ID is 5, falling back to launch ID 2
when an older Remote DLL rejects the x64 ID.

The Windows binding enumerates A1 candidates with the Remote API output-device
descriptors and writes the selected driver namespace (`Bus[0].device.wdm`,
`.mme`, `.ks` or `.asio`). The GUI uses a driver-plus-hardware ID instead of a
friendly name alone, then reads the live A1 state back before considering the
selection applied.

One dedicated `vocal-routing` thread owns login, refresh, levels, mutations and
logout. This satisfies the Remote API requirement that parameter refresh and
level queries use a single thread. The public `RoutingManager` facade dispatches
typed requests to it. Tauri commands call that facade from blocking tasks, away
from WebView and audio callbacks. No DLL is loaded until the first inspection or
control request. Dropping the manager joins its thread and logs out; the applied
mixer configuration persists until explicitly restored.

`apps/tauri/src-tauri/src/routing.rs` validates live Windows endpoints, serializes
mutations with session/configuration commands, and compares configuration
revisions. External routing cannot be changed during an audio session. A preview
token also checks the current mixer values and A1 identity before applying;
concurrent/manual changes require a fresh preview. Wizard drafts stay outside
automatic configuration saving.

## Backup and recovery

Before modifying Banana, the controller flushes a JSON recovery record and
publishes it atomically:

```text
<Tauri app_local_data_dir>/routing/voicemeeter-active.json
```

On Windows this is under `%LOCALAPPDATA%/<app identifier>/routing/`.
The assistant displays the full path. The record contains the original/desired
allowlisted mixer parameters, original/target A1 descriptors, and vocal-fast endpoint IDs, including the chosen
B2 recording endpoint. It survives app restarts. Older records without the B2
field remain readable; an ambiguous B2 device prompts the user to restore and
set up again. Another preset cannot replace an active recovery record.

Writes are asynchronous in the vendor API; the controller refreshes and verifies
the requested values with a bounded timeout. An apply failure attempts to restore
original values. If restoration fails, the record is retained and the error
explains this. The Tauri adapter saves endpoint selection after mixer apply;
if that save fails it restores the mixer. A crash between those steps leaves a
recovery record that accepts either original or applied device selections.

**Restore previous connection** restores vocal-fast device selections and only
mixer parameters that this transaction actually changed, then removes the
recovery record. Settings that already matched the preset are left under the
user's control. A later manual change to an affected parameter or to vocal-fast's
selected devices causes a conflict. The guide lists each conflicting value and
the original/applied values; return it to either one, then retry. Known mixer
conflicts are reported before saving app device selections, and checked again
immediately before restoring mixer values. A stopped Banana can be started
before retrying. Malformed, oversized or unexpected recovery records are rejected.

While the guide is open on Audio routing or Settings, lightweight mixer status
polling refreshes levels and deviations once per second, after the prior read
finishes. It does not enumerate Windows endpoints on the polling path, stops
while the page/window is hidden or a setup operation is pending, and discards
late replies after leaving and reopening the guide. Device lists refresh on
explicit detection. Mixer readiness and app device selection are checked
separately; a configured mixer cannot hide a missing endpoint or changed
vocal-fast capture/render selection.

## Distribution and references

The application links to the official installer and manual. It does not bundle
Voicemeeter drivers, installer or Remote DLL. Driver installation/reboot and the
target application's microphone selection remain explicit user steps.

- [Official Banana download](https://vb-audio.com/Voicemeeter/banana.htm)
- [Banana user manual](https://vb-audio.com/Voicemeeter/VoicemeeterBanana_UserManual.pdf)
- [Official Remote SDK and header](https://github.com/vburel2018/Voicemeeter-SDK)
- [Remote API documentation](https://download.vb-audio.com/Download_CABLE/VoicemeeterRemoteAPI.pdf)

## Verification

Automated tests cover B2 isolation, persistence/restart recovery, partial apply
rollback, stale previews/A1 changes, manual-edit conflicts, journal allowlists,
invalid parameter values, thread affinity and endpoint direction. Tauri tests
cover revision guards and cancellation of stale startup model restoration.

Local read-only inspection on 2026-10-11 identified installed Banana 2.1.3.0,
edition 2, readable AUX/B2 meters, and two enumerated KS output devices. This
machine had no configured A1 output; the assistant now exposes those devices and
allows A1 to be configured before preview/apply. The active Windows session
exposes only a Remote Audio playback endpoint, with no physical capture or
AUX/B2 endpoints. Successful physical microphone
through a target application's B2 input requires that hardware setup; unit/UI
tests do not establish live audio latency or audibility.

Validation: root all-feature check and 264 workspace tests passed (20 ignored);
29 Tauri tests, 38 frontend tests, production frontend build and the Windows
TensorRT Debug build passed. A local Playwright fixture additionally exercised
the four-step assistant, exact apply arguments, virtual-capture exclusion,
session locks, restart/failed-apply recovery, restoration, escaping and
light/dark/620 px layouts. Additional regression coverage verifies B2 identity
after restart, automatic mixer-only refresh, restoration conflicts, stopped
mixer controls and hidden-page polling. Generated scripts/screenshots remain under
`target/windows-ui-probe/`.

```powershell
rtk cargo run -p vocal-routing --example inspect
rtk cargo test -p vocal-routing
rtk cargo test --manifest-path apps/tauri/src-tauri/Cargo.toml --lib
```
