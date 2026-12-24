import { icon, type IconName } from './icons';
import { escapeHtml } from './format';
import { defaultConfig, type GuiConfig, type ProcessingBackendCatalog } from './types';
import { renderSaveStatus } from './save-status';
import { backendAvailable, renderProcessingBackend as renderBackendView } from './processing-backend';
import { renderComponentDetails } from './model-components';
import { preparationActive, renderPreparationProgress } from './preparation-progress';
import type { AppState } from './app-state';
import { configLocked, conversionLocked, dependencyGateRequired, modelSelectionLabel } from './workspace-selectors';

export function button(
  state: AppState,
  id: string,
  label: string,
  iconName?: IconName,
  kind = 'secondary',
  disabled = false,
  title?: string,
): string {
  const work: Record<string, [string, string]> = {
    load: ['load-model', 'Loading…'], unload: ['unload-model', 'Unloading…'],
    scanModels: ['scan-models', 'Scanning…'], settingsScanModels: ['settings-scan-models', 'Scanning…'],
    browseModels: ['browse-models', 'Opening…'], settingsBrowseModels: ['settings-browse-models', 'Opening…'],
    save: ['save-config', 'Saving…'], settingsSave: ['save-config', 'Saving…'],
    refreshDevices: ['refresh-devices', 'Detecting…'], settingsRefreshDevices: ['refresh-devices', 'Detecting…'],
    start: ['start-session', 'Starting…'], stop: ['stop-session', 'Stopping…'],
  };
  const loading = !!work[id] && (state.activeAction === work[id][0] || id === 'load' && preparationActive(state.preparationStatus) && state.preparationStatus?.kind === 'loadModel');
  return `<button id="${id}" class="button ${kind}" ${disabled ? 'disabled' : ''} ${loading ? 'aria-busy="true"' : ''} ${title ? `title="${escapeHtml(title)}"` : ''}>${loading ? '<span class="button-spinner" aria-hidden="true"></span>' : iconName ? icon(iconName, 16) : ''}<span>${loading ? work[id][1] : label}</span></button>`;
}

export function panelHeader(kicker: string, title: string, action = ''): string {
  return `<div class="panel-header"><div><div class="kicker">${kicker}</div><h2>${title}</h2></div>${action}</div>`;
}

export function slider(
  state: AppState,
  id: string,
  label: string,
  value: string,
  number: number,
  min: number,
  max: number,
  step: number,
  disabled = false,
): string {
  return `<label class="slider-field"><span><span>${label}</span><output id="${id}Value">${value}</output></span><input id="${id}" ${disabled || conversionLocked(state) ? 'disabled' : ''} type="range" min="${min}" max="${max}" step="${step}" value="${number}"/></label>`;
}

export function deviceOptions(state: AppState, kind: 'input' | 'output', selected: string | null): string {
  const available = state.devices?.devices.filter((device) => (kind === 'input' ? device.input : device.output)) ?? [];
  const options = [`<option value="" ${selected ? '' : 'selected'}>System default</option>`];
  if (selected && !available.some((device) => device.id === selected)) {
    options.push(`<option value="${escapeHtml(selected)}" selected disabled>Selected device unavailable</option>`);
  }
  for (const device of available) {
    const suffix = device.sampleRate ? ` · ${device.sampleRate} Hz` : '';
    const selectedAttr = selected === device.id ? 'selected' : '';
    const isDefault = kind === 'input' ? device.defaultInput : device.defaultOutput;
    options.push(
      `<option value="${escapeHtml(device.id)}" ${selectedAttr}>${escapeHtml(device.name)}${suffix}${isDefault ? ' · default' : ''}</option>`,
    );
  }
  return options.join('');
}

export function renderConfigPersistence(state: AppState): string {
  return renderSaveStatus({
    connected: state.channelConnected,
    conflict: state.draftConflict,
    error: state.automaticSaveError?.message ?? null,
    pending: state.automaticConfigIsDirty(),
    saving: state.automaticSaveState === 'saving',
    profileDirty: state.profileIsDirty(),
    locked: configLocked(state),
    recentlySaved: performance.now() < state.savedFeedbackUntil,
  });
}

export function renderProcessingBackend(state: AppState, config: GuiConfig, catalog: ProcessingBackendCatalog | null, locked: boolean, prefix = ''): string {
  const components = state.selectedComponents();
  const pending = state.busy && (state.activeAction === 'load-model' || state.activeAction === 'prepare-tensorrt' || state.activeAction === 'save-config')
    && (!state.preparationStatus || state.preparationStatus.operationId <= state.actionPreparationId);
  const progress = pending ? {
    operationId: -1, revision: 0, kind: 'loadModel' as const, phase: 'inspecting' as const,
    message: state.activeAction === 'save-config' ? 'Sending configuration to the runtime…' : 'Starting model preparation…',
    elapsedMs: 0, clockStartedAt: state.actionStartedAt, completedSteps: 0, totalSteps: null, cacheHit: false,
  } : state.preparationStatus;
  return renderComponentDetails(components, state.modelInspectionError)
    + renderBackendView(config, catalog, locked, prefix, components, state.snapshot && progress ? { ...state.snapshot, preparation: progress } : state.snapshot, state.modelSelectionPath())
    + (!state.snapshot ? renderPreparationProgress(progress, prefix) : '');
}

export function syncDraftControls(state: AppState): void {
  const locked = configLocked(state) || !!state.automaticSaveRequest;
  const disabled = locked || !state.profileIsDirty() || state.automaticConfigIsDirty() || state.draftConflict;
  for (const id of ['save', 'settingsSave']) {
    const control = document.querySelector<HTMLButtonElement>(`#${id}`);
    if (control) control.disabled = disabled;
  }
  const dirty = state.configIsDirty();
  const start = document.querySelector<HTMLButtonElement>('#start');
  if (start) start.disabled = locked || dirty || !state.snapshot?.engine || !backendAvailable({ ...state.snapshot.config, backendAuto: false }, state.processingBackends) || state.profileBuildRequired();
  const load = document.querySelector<HTMLButtonElement>('#load');
  const activeConfig = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
  if (load) load.disabled = locked || state.automaticConfigIsDirty() || !state.modelSelectionPath().trim() || state.selectedComponents()?.synth.present === false || !backendAvailable(activeConfig, state.processingBackends) || (dependencyGateRequired(state, activeConfig) && !!state.modelDependencyStatus && state.modelDependencyStatus.phase !== 'ready');
  const indexSlider = document.querySelector<HTMLInputElement>('#index');
  if (indexSlider) indexSlider.disabled = conversionLocked(state) || !state.supportsRetrieval();
  document.querySelectorAll<HTMLButtonElement>('[data-prepare-backend]').forEach((control) => {
    const config = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
    control.disabled = locked || state.configIsDirty() || state.draftConflict || !state.modelSelectionPath().trim()
      || !config.tensorrt.hubertSource || !config.tensorrt.rmvpeSource
      || !backendAvailable(config, state.processingBackends);
  });
  const unload = document.querySelector<HTMLButtonElement>('#unload');
  if (unload) unload.disabled = locked || !state.snapshot?.model;
  const selectionStatus = document.querySelector<HTMLElement>('#modelSelectionStatus');
  if (selectionStatus) selectionStatus.textContent = modelSelectionLabel(state);
}
