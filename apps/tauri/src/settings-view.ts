import { runningInTauri } from './native-window';
import { icon } from './icons';
import { escapeHtml, themeLabel } from './format';
import type { GuiConfig } from './types';
import { renderSessionProfiles } from './session-profiles';
import { renderAudioRoute } from './audio-routing';
import type { AppState } from './app-state';
import { pipelineBusy } from './workspace-selectors';
import { button, deviceOptions, renderProcessingBackend } from './workspace-controls';

export function renderSettingsPanel(state: AppState, config: GuiConfig): string {
  const running = state.snapshot?.lifecycle === 'running';
  const locked = state.busy || pipelineBusy(state) || running || !!state.snapshot?.audio.active || state.snapshot?.lifecycle === 'loading' || state.snapshot?.lifecycle === 'stopping';
  const dirty = state.profileIsDirty();
  const inputDeviceCount = state.devices?.devices.filter((device) => device.input).length ?? 0;
  const outputDeviceCount = state.devices?.devices.filter((device) => device.output).length ?? 0;
  const rates = [...new Set([16_000, 24_000, 44_100, 48_000, 96_000, config.inputFormat.sampleRate])].sort((a, b) => a - b);
  const rateOptions = rates
    .map((rate) => `<option value="${rate}" ${config.inputFormat.sampleRate === rate ? 'selected' : ''}>${rate.toLocaleString()} Hz</option>`)
    .join('');
  const blockFrames = [...new Set([240, 480, 960, 1920, config.blockFrames])].sort((a, b) => a - b);
  const blockFrameOptions = blockFrames
    .map((frames) => `<option value="${frames}" ${config.blockFrames === frames ? 'selected' : ''}>${frames} · ${(frames / config.inputFormat.sampleRate * 1000).toFixed(1)} ms</option>`)
    .join('');
  const themeOptions = (['system', 'light', 'dark'] as const)
    .map((theme) => `<button type="button" class="settings-choice ${state.themePreference === theme ? 'active' : ''}" data-theme-choice="${theme}" aria-pressed="${state.themePreference === theme}">${icon(theme === 'system' ? 'desktop' : theme === 'light' ? 'sun' : 'moon', 15)}<span>${themeLabel(theme)}</span></button>`)
    .join('');
  const conflict = state.draftConflict
    ? `<div class="settings-conflict" role="alert">${icon('alert', 15)}<span>This configuration changed in another window. Reload it before saving your draft.</span><button id="settingsReload" class="button ghost compact">Reload</button></div>`
    : '';
  return `<section class="settings-panel panel ${state.activeSection === 'settings' ? 'is-active' : ''}" aria-labelledby="settings-title">
    <div class="settings-heading"><div class="kicker">APPLICATION SETTINGS</div><h2 id="settings-title">Control the session from one place.</h2><p>Audio, model library, and realtime budget share the same revisioned configuration as Studio.</p></div>
    <div class="settings-toolbar"><div class="settings-toolbar-caption"><strong>Session profile</strong><span>Save to apply your selected preset.</span></div><div class="settings-toolbar-actions">${button(state, 'settingsReset', 'Discard profile', 'refresh', 'ghost', locked || !dirty)}${button(state, 'settingsSave', 'Save profile', 'check', 'primary', locked || !dirty || state.draftConflict || state.automaticConfigIsDirty())}</div></div>
    ${conflict}
    <div class="settings-grid">
      <article class="settings-card settings-card-wide settings-appearance"><div class="settings-card-heading"><div class="settings-card-icon">${icon(state.themePreference === 'dark' ? 'moon' : state.themePreference === 'light' ? 'sun' : 'desktop', 18)}</div><div><h3>Appearance</h3><p>Choose the surface contrast for every vocal-fast window.</p></div></div><div class="settings-choice-list" role="group" aria-label="Theme preference">${themeOptions}</div></article>
      <article class="settings-card settings-card-wide"><div class="settings-card-heading"><div class="settings-card-icon">${icon('speaker', 18)}</div><div><h3>Audio routing</h3><p>Saved automatically. Device changes apply on the next Start.</p></div><div class="settings-card-actions">${button(state, 'settingsRefreshDevices', 'Refresh', 'refresh', 'icon-only', state.busy, 'Refresh audio devices')}<span class="settings-card-badge">${state.devices ? `${inputDeviceCount} in · ${outputDeviceCount} out` : 'Not queried'}</span></div></div><div class="settings-form-grid"><label class="field-label">Capture<select id="settings-inputDevice" ${locked ? 'disabled' : ''}>${deviceOptions(state, 'input', config.inputDevice)}</select></label><label class="field-label">Render<select id="settings-outputDevice" ${locked ? 'disabled' : ''}>${deviceOptions(state, 'output', config.outputDevice)}</select></label><label class="field-label">Worker sample rate<select id="settings-inputRate" disabled>${rateOptions}</select></label><label class="field-label">Worker channels<input id="settings-channels" type="number" min="1" max="8" step="1" value="${config.inputFormat.channels}" disabled/></label></div>${renderAudioRoute(state.snapshot?.audio.route ?? null)}</article>
      <article class="settings-card settings-card-wide"><div class="settings-card-heading"><div class="settings-card-icon">${icon('cpu', 18)}</div><div><h3>Session profile</h3><p>Choose a preset while idle, then click Save profile.</p></div></div>${renderSessionProfiles(config.tensorrt.profile, locked, 'settings-')}</article>
      <article class="settings-card"><div class="settings-card-heading"><div class="settings-card-icon">${icon('chart', 18)}</div><div><h3>Realtime budget</h3><p>Keep the worker responsive without starving device callbacks.</p></div></div><div class="settings-form-grid"><label class="field-label">Block frames<select id="settings-blockFrames" disabled>${blockFrameOptions}</select></label><label class="field-label">Queue depth<input id="settings-queueBlocks" type="number" min="1" max="64" step="1" value="${config.queueBlocks}" disabled/></label></div><div class="settings-budget"><span>${icon('chart', 13)} Estimated buffered age</span><strong>${((config.blockFrames * (config.queueBlocks + 1) / config.inputFormat.sampleRate) * 1000).toFixed(1)} ms</strong></div></article>
      <article class="settings-card"><div class="settings-card-heading"><div class="settings-card-icon">${icon('database', 18)}</div><div><h3>Model library</h3><p>Persist the folder used for model discovery.</p></div></div><label class="field-label">Library folder<input id="settings-modelDirectory" value="${escapeHtml(config.modelDirectory ?? '')}" placeholder="Choose a model folder…" ${locked ? 'disabled' : ''}/></label><div class="settings-inline-actions">${button(state, 'settingsBrowseModels', 'Browse', 'folder', 'secondary', locked || !runningInTauri())}${button(state, 'settingsScanModels', 'Scan library', 'refresh', 'ghost', locked)}</div></article>
      <article class="settings-card settings-card-wide">${renderProcessingBackend(state, config, state.processingBackends, locked, 'settings-')}</article>
      <article class="settings-card settings-card-wide settings-about"><div class="settings-card-heading"><div class="settings-card-icon">${icon('keyboard', 18)}</div><div><h3>Window and keyboard</h3><p><kbd>Space</kbd> starts or stops a session. <kbd>Ctrl R</kbd> refreshes the runtime snapshot. Settings are shared across Studio and auxiliary windows.</p></div><button id="settingsStudio" class="button secondary">Open Studio</button></div></article>
    </div>
  </section>`;
}
