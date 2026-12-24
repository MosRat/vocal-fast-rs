import { runningInTauri } from './native-window';
import { renderPitchMatching } from './pitch-controls';
import { icon, type IconName } from './icons';
import { displayPath, escapeHtml, formatBytes, lifecycleLabel, samePath, statusTone, themeLabel } from './format';
import { defaultConfig, type ErrorReport, type ModelDependencyStatus, type WorkspaceRoute } from './types';
import { patchView } from './view';
import { renderSessionProfiles } from './session-profiles';
import { renderAudioRoute } from './audio-routing';
import { renderDiagnostics } from './diagnostics';
import { renderStartup } from './startup';
import { errorTitle } from './error-report';
import { backendAvailable } from './processing-backend';
import { renderComponentBadges } from './model-components';
import { preparationActive, renderPreparationProgress } from './preparation-progress';
import { routeCopy } from './router';
import type { ModelManagement } from './model-management';
import type { ObsIntegration } from './obs-integration';
import type { RoutingWizard } from './routing-wizard';
import type { AppState } from './app-state';
import { pipelineBusy, configLocked, conversionLocked, dependencyActive, dependencyGateRequired, modelSelectionLabel } from './workspace-selectors';
import { button, panelHeader, slider, deviceOptions, renderConfigPersistence, renderProcessingBackend, syncDraftControls } from './workspace-controls';
import { renderSettingsPanel } from './settings-view';

function renderWorkspacePreparation(state: AppState): string {
  if (!preparationActive(state.preparationStatus) && (state.snapshot?.modelRestorePending || (state.activeAction === 'restore-model' && (state.preparationStatus?.operationId ?? 0) <= state.actionPreparationId))) {
    return renderPreparationProgress({
      operationId: -1, revision: 0, kind: 'loadModel', phase: 'inspecting',
      message: 'Preparing your saved voice model in this workspace…',
      elapsedMs: 0, clockStartedAt: state.actionStartedAt || state.splashStartedAt, completedSteps: 0, totalSteps: null, cacheHit: false,
    }, 'workspace-');
  }
  return renderPreparationProgress(state.preparationStatus, 'workspace-');
}

function renderErrorDialog(state: AppState, report: ErrorReport): string {
  const context = report.details;
  const recovery = context ? `<div class="audio-error-recovery">${context.deviceName ? `<strong>${escapeHtml(context.deviceName)}</strong>` : ''}${context.hresult ? `<span class="tag">${escapeHtml(context.hresult)}</span>` : ''}<ul>${context.suggestions.map(suggestion => `<li>${escapeHtml(suggestion)}</li>`).join('')}</ul></div>` : '';
  return `<div class="error-dialog-backdrop" role="presentation"><section class="error-dialog" role="alertdialog" aria-modal="true" aria-labelledby="error-dialog-title"><div class="error-dialog-icon">${icon('alert', 20)}</div><div class="error-dialog-body"><div class="kicker">RUNTIME NOTICE</div><h2 id="error-dialog-title">${escapeHtml(errorTitle(report))}</h2><p>${escapeHtml(report.message)}</p>${recovery}<details><summary>Technical details</summary><code>${escapeHtml(JSON.stringify(report, null, 2))}</code></details><div class="error-dialog-actions">${context ? button(state, 'errorAudioRouting', 'Audio routing', 'speaker', 'primary') : ''}<button id="copyError" class="button secondary">${icon('keyboard', 15)}<span>Copy details</span></button>${report.recoverable ? button(state, 'dismissError', 'Dismiss', 'close', 'ghost') : ''}</div></div></section></div>`;
}

function renderTitlebar(state: AppState): string {
  return `<header class="titlebar" data-tauri-drag-region><div class="titlebar-brand"><div class="app-glyph">${icon('waveform', 17)}</div><span>vocal-fast</span><span class="titlebar-divider"></span><span class="titlebar-context">${state.activeSection === 'settings' ? 'Settings' : state.activeSection === 'diagnostics' ? 'Diagnostics' : 'Studio'}</span></div><div class="titlebar-tools">${import.meta.env.DEV ? `<button id="openInspect" class="titlebar-tool" title="Open WebView inspector">${icon('inspect', 15)}<span>Inspect</span></button>` : ''}</div><div class="titlebar-actions"><button id="minimizeWindow" class="window-button" title="Minimize">${icon('minimize', 15)}</button><button id="maximizeWindow" class="window-button" title="Maximize">${icon(state.windowMaximized ? 'restore' : 'maximize', 14)}</button><button id="closeWindow" class="window-button close" title="Close">${icon('close', 15)}</button></div></header>`;
}

function renderTabs(state: AppState): string {
  const tabs: ReadonlyArray<readonly [WorkspaceRoute, string, IconName]> = [
    ['studio', 'Studio', 'waveform'],
    ['models', 'Models', 'database'],
    ['audio', 'Audio routing', 'speaker'],
    ['tuning', 'Voice controls', 'sliders'],
    ['diagnostics', 'Diagnostics', 'chart'],
  ];
  return `<div class="workspace-tabs" role="tablist" aria-label="Workspace views">${tabs.map(([route, label, iconName]) => `<button id="${route}-tab" class="workspace-tab ${state.activeSection === route ? 'active' : ''}" data-route="${route}" role="tab" aria-selected="${state.activeSection === route}" aria-controls="${route}-view">${icon(iconName, 15)}<span>${label}</span></button>`).join('')}</div>`;
}

function renderSidebar(state: AppState): string {
  const navItem = (id: string, label: string, iconName: IconName) =>
    `<button class="nav-item ${state.activeSection === id ? 'active' : ''}" data-section="${id}" aria-label="${label}" aria-current="${state.activeSection === id ? 'page' : 'false'}" title="${label}">${icon(iconName, 17)}<span>${label}</span></button>`;
  return `<aside class="sidebar">
    <div class="sidebar-heading"><div class="brand-mark">${icon('waveform', 17)}</div><div><strong>Vocal Studio</strong><span>Realtime workspace</span></div></div>
    <div class="sidebar-navigation"><div class="nav-label">Workspace</div>
    <nav class="nav-list" aria-label="Workspace navigation">${navItem('studio', 'Studio', 'waveform')}${navItem('models', 'Models', 'database')}${navItem('audio', 'Audio routing', 'speaker')}${navItem('tuning', 'Voice controls', 'sliders')}${navItem('diagnostics', 'Diagnostics', 'chart')}</nav>
    <div class="nav-label nav-label-settings">Application</div>
    <nav class="nav-list" aria-label="Application navigation">${navItem('settings', 'Settings', 'settings')}</nav></div>
    <div class="sidebar-bottom"><div class="shortcut-hint">${icon('keyboard', 15)}<span><kbd>Space</kbd> Start or stop</span></div>
    <button id="themeButton" class="theme-button" title="Change appearance">${icon(state.themePreference === 'dark' ? 'moon' : state.themePreference === 'light' ? 'sun' : 'desktop', 16)}<span>${themeLabel(state.themePreference)}</span><span class="chevron">${icon('chevron', 14)}</span></button>
    <div class="sidebar-footer">${renderConfigPersistence(state)}<div class="sidebar-connection" title="${state.channelConnected ? 'Control channel connected' : 'Connecting to runtime…'}"><span class="connection-dot ${state.channelConnected ? 'online' : ''}"></span><span class="connection-label">${state.channelConnected ? 'Control channel connected' : 'Connecting to runtime…'}</span></div></div></div>
  </aside>`;
}

function renderModelControls(state: AppState, locked: boolean): string {
  const path = displayPath(state.modelSelectionPath());
  const config = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
  const components = state.selectedComponents();
  const acousticOnly = !!components && !components.synth.present && (components.hubert.present || components.rmvpe.present);
  const dependencyBlocked = dependencyGateRequired(state, config) && !!state.modelDependencyStatus && state.modelDependencyStatus.phase !== 'ready';
  return `<div class="model-actions"><div class="model-path-row"><input id="modelPath" aria-label="Model path" title="${escapeHtml(path)}" value="${escapeHtml(path)}" placeholder="Paste a model path…" ${locked ? 'disabled' : ''}/></div>${acousticOnly ? renderAcousticRegistration(state, locked) : renderDependencySetup(state, locked)}<div class="model-action-row"><span id="modelSelectionStatus" class="model-selection-status" role="status">${modelSelectionLabel(state)}</span><div class="model-buttons">${button(state, 'load', 'Load', 'folder', 'primary compact', locked || !path.trim() || acousticOnly || !backendAvailable(config, state.processingBackends) || dependencyBlocked, 'Load selected model')}${button(state, 'unload', 'Unload', undefined, 'secondary compact', locked || !state.snapshot?.model, 'Unload the current model')}</div></div></div>`;
}

function renderAcousticRegistration(state: AppState, locked: boolean): string {
  const path = state.modelSelectionPath().trim();
  const components = state.selectedComponents();
  if (!components || components.synth.present) return '';
  const isHubert = components.hubert.present;
  const label = isHubert ? 'HuBERT' : 'RMVPE';
  const currentShared = isHubert ? state.sharedHubertSource : state.sharedRmvpeSource;
  const alreadyRegistered = !!currentShared && samePath(currentShared, path);
  return `<section class="model-dependency-setup" role="status" aria-live="polite"><div class="dependency-heading"><strong>Shared ${label} weight (not a standalone voice)</strong><span>${alreadyRegistered ? 'Active' : 'Acoustic component'}</span></div><p>Register this file as the shared ${label} source, then select a Synth-only voice model to bind and load it offline.</p><div class="dependency-actions"><button id="registerSharedAcoustic" class="button primary compact" ${locked || alreadyRegistered ? 'disabled' : ''}>${icon('check', 14)}${alreadyRegistered ? `Registered as shared ${label}` : `Use as shared ${label}`}</button></div></section>`;
}

function renderDependencySetup(state: AppState, locked: boolean): string {
  const status = state.modelDependencyStatus;
  const hasManualSources = !!(state.effectiveHubertSource() || state.effectiveRmvpeSource());
  const pickButtons = `<button id="pickHubertDependency" class="button ghost compact" ${locked ? 'disabled' : ''}>Choose HuBERT</button><button id="pickRmvpeDependency" class="button ghost compact" ${locked ? 'disabled' : ''}>Choose RMVPE</button>${hasManualSources ? `<button id="clearModelDependencies" class="button ghost compact" ${locked ? 'disabled' : ''}>Reset sources</button>` : ''}`;
  if (!status || status.phase === 'idle' || status.phase === 'ready') {
    if (hasManualSources && state.modelInspectionError) {
      return `<section class="model-dependency-setup failed" role="status" aria-live="polite"><div class="dependency-heading"><strong>${escapeHtml(state.modelInspectionError)}</strong><span>Override error</span></div><p>Reset manual acoustic sources to fall back to your shared folder, or pick compatible weights.</p><div class="dependency-actions">${pickButtons}</div></section>`;
    }
    return '';
  }
  const item = (label: string, value: ModelDependencyStatus['hubert']) => `<span class="dependency-item"><strong>${label}</strong><span>${value.present ? `Ready · ${formatBytes(value.sizeBytes)}` : `Missing${value.expectedSizeBytes ? ` · ${formatBytes(value.expectedSizeBytes)}` : ''}`}</span></span>`;
  const active = dependencyActive(status);
  const precheckBinding = status.phase === 'binding' && !active;
  const progress = status.totalBytes ? ` · ${formatBytes(status.downloadedBytes)} / ${formatBytes(status.totalBytes)}` : '';
  const actions = status.phase === 'needsConsent' || precheckBinding
    ? `<button id="installModelDependencies" class="button primary compact" ${locked ? 'disabled' : ''}>${icon(precheckBinding ? 'sparkle' : 'download', 14)}${precheckBinding ? 'Prepare and continue' : 'Download and continue'}</button>${pickButtons}`
    : active ? `<button id="cancelModelDependencies" class="button ghost compact">Cancel</button>`
      : status.phase === 'failed' || status.phase === 'cancelled' ? `<button id="installModelDependencies" class="button secondary compact" ${locked ? 'disabled' : ''}>Retry</button>${pickButtons}` : '';
  return `<section class="model-dependency-setup ${status.phase === 'failed' ? 'failed' : ''}" role="status" aria-live="polite"><div class="dependency-heading"><strong>${escapeHtml(status.message)}</strong><span>${active ? `${escapeHtml(status.phase)}${progress}` : precheckBinding ? 'Ready to bind locally' : 'Setup required'}</span></div><div class="dependency-items">${item('HuBERT', status.hubert)}${item('RMVPE', status.rmvpe)}</div>${status.phase === 'needsConsent' ? '<p>Shared acoustic models are downloaded once and reused by every voice model on this device.</p>' : ''}<div class="dependency-actions">${actions}</div></section>`;
}

function renderModelCatalog(state: AppState, locked: boolean): string {
  if (state.activeAction?.includes('scan-models') || state.activeAction?.includes('browse-models')) return renderPreparationProgress({
    operationId: -1, revision: 0, kind: null, phase: 'inspecting', message: 'Scanning model metadata and component directories…',
    elapsedMs: 0, clockStartedAt: state.actionStartedAt, completedSteps: 0, totalSteps: null, cacheHit: false,
  }, 'library-');
  if (!state.modelCatalog) {
    return `<div class="model-library-empty"><span class="model-library-empty-icon">${icon('database', 17)}</span><span>Choose a model library folder and scan it to discover VFRM caches and manifests.</span></div>`;
  }
  const entries = state.modelCatalog.entries
    .map((entry) => {
      const selected = samePath(state.modelSelectionPath(), entry.path);
      const loaded = !!state.snapshot?.model && samePath(state.snapshot.config.modelPath, entry.path);
      return `<button class="model-library-entry ${selected ? 'selected' : ''}" data-model-path="${escapeHtml(entry.path)}" title="${escapeHtml(displayPath(entry.path))}" aria-pressed="${selected}" ${locked ? 'disabled' : ''}><span class="model-library-entry-mark">${icon(entry.kind === 'vfrm' ? 'database' : 'folder', 16)}</span><span class="model-library-entry-copy"><strong>${escapeHtml(entry.displayName)}</strong><small>${escapeHtml(entry.architecture)} · v${escapeHtml(entry.version)} · ${entry.sampleRate.toLocaleString()} Hz</small>${renderComponentBadges(entry.components)}</span><span class="model-library-entry-meta"><small>${formatBytes(entry.sizeBytes)}</small><small>${loaded ? 'Loaded' : selected ? 'Selected' : entry.components?.automaticTensorRt ? 'Complete' : entry.kind.toUpperCase()}</small></span></button>`;
    })
    .join('');
  const issue = state.modelCatalog.issues.length
    ? `<details class="model-library-issues"><summary>${icon('alert', 14)}<span>${state.modelCatalog.issues.length} artifact${state.modelCatalog.issues.length === 1 ? '' : 's'} skipped</span></summary><ul>${state.modelCatalog.issues.map((item) => `<li><strong>${escapeHtml(displayPath(item.path))}</strong><span>${escapeHtml(item.message)}</span></li>`).join('')}</ul></details>`
    : '';
  return `<div class="model-library-summary"><span>${icon('folder', 14)}${escapeHtml(displayPath(state.modelCatalog.root))}</span><span>${state.modelCatalog.entries.length} model${state.modelCatalog.entries.length === 1 ? '' : 's'}</span></div>${entries || '<div class="model-library-empty compact">No supported model manifests or VFRM caches found.</div>'}${issue}`;
}

export function renderWorkspace(state: AppState, appRoot: HTMLElement, routingWizard: RoutingWizard,
  modelManagement: ModelManagement, obsIntegration: ObsIntegration, wireHandlers: () => void, splash: boolean): void {
  if (splash) {
    document.documentElement.classList.add('splash-window');
    patchView(appRoot, renderStartup(state.bootStatus, performance.now() - state.splashStartedAt));
    return;
  }
  document.documentElement.classList.remove('splash-window');
  const current = state.snapshot;
  const config = state.draftConfig ?? current?.config ?? defaultConfig();
  const audio = current?.audio;
  const report = state.localError ?? current?.lastError;
  const running = current?.lifecycle === 'running';
  const transitional = pipelineBusy(state) || current?.lifecycle === 'loading' || current?.lifecycle === 'stopping';
  const modelLocked = state.busy || transitional || running || !!audio?.active;
  const model = current?.model;
  const displayedModel = model ?? ((current?.modelRestorePending || state.activeAction === 'restore-model') ? state.startupResources?.savedModel?.summary : null);
  const preparing = preparationActive(state.preparationStatus) || !!current?.modelRestorePending;
  const status = preparing ? 'loading' : current?.lifecycle ?? 'created';
  const boot = current?.boot;
  const bootPending = boot && boot.phase !== 'ready' && boot.phase !== 'failed';
  const bootMessage = boot?.message ?? (bootPending ? 'Preparing runtime…' : null);
  const inputName = audio?.active
    ? audio.inputDevice
    : config.inputDevice
      ? state.devices?.devices.find((item) => item.id === config.inputDevice)?.name
      : null;
  const outputName = audio?.active
    ? audio.outputDevice
    : config.outputDevice
      ? state.devices?.devices.find((item) => item.id === config.outputDevice)?.name
      : null;
  const activeSection = state.activeSection;
  if (activeSection === 'audio' || activeSection === 'settings') {
    obsIntegration.ensureLoaded();
  }
  const routingLocked = configLocked(state) || !!state.automaticSaveRequest || state.automaticConfigIsDirty() || state.draftConflict;
  const studioPanels = activeSection === 'studio'
    ? `<article class="panel model-panel span-2" data-section-target="studio">${panelHeader('MODEL LIBRARY', 'Voice model', `<span class="panel-badge">${model ? icon('check', 13) + ' Loaded' : icon('database', 13) + ' Awaiting model'}</span>`)}<div class="model-library-controls"><label class="field-label"><span>Library folder</span><input id="modelDirectory" aria-label="Model library folder" value="${escapeHtml(config.modelDirectory ?? '')}" placeholder="Choose a folder containing model artifacts..." ${state.busy || transitional || running ? 'disabled' : ''}/></label><div class="model-library-actions">${button(state, 'browseModels', 'Browse', 'folder', 'secondary', state.busy || transitional || running || !runningInTauri())}${button(state, 'scanModels', 'Scan library', 'refresh', 'secondary', state.busy || transitional || running)}</div></div><div class="model-library-list">${renderModelCatalog(state, modelLocked)}</div><div class="model-layout"><div class="model-avatar">${model ? escapeHtml(model.displayName.slice(0, 1).toUpperCase()) : icon('database', 25)}</div><div class="model-details"><strong>${model ? escapeHtml(model.displayName) : 'Choose a model to begin'}</strong><span>${model ? `${escapeHtml(model.id)} · v${escapeHtml(model.version)}` : 'VFRM caches and RVC manifests are supported'}</span>${model ? `<div class="tag-row"><span class="tag">${escapeHtml(model.architecture)}</span><span class="tag">${model.sampleRate.toLocaleString()} Hz</span>${model.usesF0 ? '<span class="tag accent">F0 enabled</span>' : ''}</div>` : ''}</div>${renderModelControls(state, modelLocked)}</div>${renderProcessingBackend(state, config, state.processingBackends, modelLocked)}</article>
    <article class="panel config-panel span-2" data-section-target="studio">${panelHeader('ENGINE & STREAM', 'Session configuration', '<span class="panel-badge subtle">Three presets</span>')}${renderSessionProfiles(config.tensorrt.profile, state.busy || transitional || running)}<div class="session-config-footer"><p>Profile changes require Save. Devices, voice controls and model library settings save automatically.</p><div class="session-config-actions">${button(state, 'save', 'Save profile', 'check', 'primary', state.busy || transitional || running || !state.profileIsDirty() || state.draftConflict || state.automaticConfigIsDirty())}</div></div></article>`
    : '';
  const audioPanel = activeSection === 'audio'
    ? `<article class="panel audio-panel" data-section-target="audio">${panelHeader('AUDIO ROUTING', 'Devices', button(state, 'refreshDevices', 'Refresh', 'refresh', 'icon-only', false, 'Refresh device list'))}<div class="host-line"><span class="live-indicator ${audio?.active ? 'active' : ''}"></span><span>${state.devices ? escapeHtml(state.devices.host) : 'Audio host not queried'}</span><span class="host-count">${state.devices ? `${state.devices.devices.length} devices` : '—'}</span></div><label class="field-label">Capture<select id="inputDevice" ${modelLocked ? 'disabled' : ''}>${deviceOptions(state, 'input', config.inputDevice)}</select></label><label class="field-label">Render<select id="outputDevice" ${modelLocked ? 'disabled' : ''}>${deviceOptions(state, 'output', config.outputDevice)}</select></label><div class="route-summary"><span>${icon('speaker', 14)}${escapeHtml(inputName ?? 'System default')}</span><span class="route-arrow">→</span><span>${escapeHtml(outputName ?? 'System default')}</span></div>${renderAudioRoute(audio?.route ?? null)}${obsIntegration.render('obs-audio')}${routingWizard.render('routing-audio', routingLocked)}</article>`
    : '';
  const retrievalSupported = state.supportsRetrieval();
  const gateDb = config.conversion.responseThresholdDb ?? -60;
  const gateLabel = gateDb <= -60 ? 'Off' : `${Number.isInteger(gateDb) ? gateDb.toFixed(0) : Math.max(-59.9, gateDb).toFixed(1)} dB`;
  const tuningPanel = activeSection === 'tuning'
    ? `<article class="panel tuning-panel" data-section-target="tuning">${panelHeader('VOICE CONTROLS', 'Shape the sound', `<span class="panel-badge subtle">${running ? 'Live · instant update' : 'Auto-save · live'}</span>`)}${renderPitchMatching(config.conversion, conversionLocked(state), !!current?.engine)}<div class="slider-list">${slider(state, 'pitch', 'Additional pitch', `${config.conversion.pitchSemitones.toFixed(1)} st`, config.conversion.pitchSemitones, -24, 24, 0.1)}${slider(state, 'index', retrievalSupported ? 'Index ratio' : 'Index ratio · no index', config.conversion.indexRatio.toFixed(2), config.conversion.indexRatio, 0, 1, 0.01, !retrievalSupported)}${slider(state, 'protect', 'Unvoiced protect', config.conversion.protect.toFixed(2), config.conversion.protect, 0, 1, 0.01)}${slider(state, 'rms', 'RMS mix', config.conversion.rmsMixRate.toFixed(2), config.conversion.rmsMixRate, 0, 1, 0.01)}${slider(state, 'gate', 'Silence gate', gateLabel, gateDb, -60, 0, 0.1)}</div>${retrievalSupported ? '' : '<p class="field-hint">This voice model has no embedded retrieval index, so Index ratio stays locked at 0.</p>'}</article>`
    : '';
  const modelsPanel = activeSection === 'models' ? modelManagement.render(state.modelCatalog, modelLocked) : '';
  const diagnosticsPanel = activeSection === 'diagnostics'
    ? renderDiagnostics(audio, state.diagnosticsHistory, state.channelConnected, button(state, 'diagnosticStart', 'Start stream', 'play', 'primary', state.busy || transitional || !current?.engine || running || state.configIsDirty() || state.profileBuildRequired() || !backendAvailable(config, state.processingBackends)) + button(state, 'diagnosticStop', 'Stop', 'stop', 'secondary', state.busy || !running))
    : '';
  const settingsExtras = activeSection === 'settings'
    ? obsIntegration.render('obs-settings') + routingWizard.render('routing-settings', routingLocked)
    : '';
  const markup = `${renderTitlebar(state)}<div class="app-layout">${renderSidebar(state)}<div class="content-scroll" id="content-scroll"><main class="content"><div class="page-heading"><div><div class="kicker">REALTIME VOICE WORKSPACE</div><h1>Make every take sound like you.</h1><p>Configure your voice chain, start the stream, and keep an eye on the audio path.</p></div><div class="headline-status ${statusTone(status)}"><span class="status-dot"></span><div><strong>${lifecycleLabel(status)}</strong><small>${audio?.active ? 'Audio stream online' : state.channelConnected ? 'Runtime ready for control' : 'Waiting for runtime'}</small></div></div></div>${renderTabs(state)}${renderWorkspacePreparation(state)}${activeSection === 'settings' ? renderSettingsPanel(state, config) : ''}
    <section class="hero-panel ${running ? 'is-running' : ''}"><div class="hero-glow"></div><div class="hero-grid"></div><div class="hero-content"><div class="eyebrow-row"><span class="eyebrow-chip">${running ? 'LIVE SESSION' : 'SESSION CONTROL'}</span><span class="revision">${state.profileIsDirty() ? 'Save session profile before starting' : state.automaticConfigIsDirty() ? 'Saving settings…' : `Revision ${current?.configRevision ?? 0}`}</span></div><h2>${model ? escapeHtml(model.displayName) : 'No model loaded'}</h2><p>${model ? `${escapeHtml(model.architecture)} · ${model.sampleRate.toLocaleString()} Hz · ${model.featureDims} feature dimensions${model.usesF0 ? ' · F0 enabled' : ''}` : 'Load a .vfr cache or model manifest to prepare your voice chain.'}</p><div class="hero-wave" aria-hidden="true"><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span></div><div class="hero-actions">${button(state, 'start', running ? 'Streaming' : 'Start stream', running ? 'check' : 'play', 'primary', state.busy || transitional || !current?.engine || running || state.configIsDirty() || state.profileBuildRequired() || !backendAvailable(config, state.processingBackends))}${button(state, 'stop', 'Stop', 'stop', 'secondary', state.busy || !running)}${button(state, 'demo', 'Test block', 'sparkle', 'ghost', state.busy || !running || !!audio?.active, 'Run one synthetic block through the engine')}</div>${renderAudioRoute(audio?.route ?? null, true)}</div><div class="hero-orb"><div class="orb-ring ring-one"></div><div class="orb-ring ring-two"></div><div class="orb-core">${icon('waveform', 42)}</div><span class="orb-caption">${running ? 'Listening' : 'Standby'}</span></div></section>
    <section class="workspace-grid">${studioPanels}${audioPanel}${tuningPanel}${modelsPanel}${diagnosticsPanel}</section>
    ${bootMessage ? `<section class="boot-strip ${bootPending ? 'pending' : ''}"><span class="boot-strip-dot"></span><div><strong>${bootPending ? 'Starting vocal-fast' : 'Startup notice'}</strong><span>${escapeHtml(bootMessage)}</span></div></section>` : ''}${report ? `<section class="error-banner" role="alert"><div class="error-icon">${icon('alert', 18)}</div><div><strong>${escapeHtml(report.code)}</strong><span>${escapeHtml(report.message)}</span></div><div class="error-actions"><button id="showErrorDetails" class="button ghost">Details</button>${report.recoverable ? button(state, 'clearError', 'Dismiss', 'close', 'ghost') : ''}</div></section>` : ''}<footer class="app-footer"><span>Audio stays in the Rust worker; this surface receives snapshots and metrics.</span><span>${icon('keyboard', 13)} <kbd>Space</kbd> session · <kbd>Ctrl R</kbd> refresh</span></footer></main></div></div>${report && state.errorDialogOpen ? renderErrorDialog(state, report) : ''}`;
  const changed = patchView(appRoot, markup, [activeSection, preparing, !!model, displayedModel?.displayName, settingsExtras], view => {
    const content = view.querySelector<HTMLElement>('main.content');
    if (content) {
      if (preparing) {
        const detail = content.querySelector('.headline-status small');
        if (detail) detail.textContent = 'Audio starts after preparation';
      }
      if (!model && displayedModel) {
        const title = content.querySelector('.hero-content h2');
        const description = content.querySelector('.hero-content > p');
        const caption = content.querySelector('.orb-caption');
        if (title) title.textContent = displayedModel.displayName;
        if (description) description.textContent = 'Preparing the saved model · audio becomes available when the engine is ready.';
        if (caption) caption.textContent = 'Preparing';
      }
      content.classList.toggle('settings-route', activeSection === 'settings');
      content.classList.toggle('diagnostics-route', activeSection === 'diagnostics');
      const copy = routeCopy(activeSection);
      const pageTitle = content.querySelector<HTMLElement>('.page-heading h1');
      const pageDescription = content.querySelector<HTMLElement>('.page-heading p');
      if (pageTitle) pageTitle.textContent = copy.title;
      if (pageDescription) pageDescription.textContent = copy.description;
      const workspace = content.querySelector<HTMLElement>('.workspace-grid');
      workspace?.classList.add(`route-${activeSection}`);
      if (activeSection === 'settings') {
        const settingsAudio = content.querySelector('#settings-inputDevice')?.closest('.settings-card');
        settingsAudio?.insertAdjacentHTML('beforeend', settingsExtras);
      }
      const seenTargets = new Set<string>();
      content.querySelectorAll<HTMLElement>('[data-section-target]').forEach((panel) => {
        const target = panel.dataset.sectionTarget;
        if (target && !seenTargets.has(target)) {
          panel.id = `${target}-view`;
          seenTargets.add(target);
        }
        panel.classList.add('route-panel');
        panel.setAttribute('role', 'tabpanel');
        if (target) panel.setAttribute('aria-labelledby', `${target}-tab`);
        panel.classList.toggle('is-active', target === activeSection);
      });
    }
  });
  if (changed) wireHandlers();
  syncDraftControls(state);
  routingWizard.setVisible(document.visibilityState === 'visible' && (state.activeSection === 'audio' || state.activeSection === 'settings'));
}
