import type { SessionCommands } from './session-commands';
import { defaultConfig, type GuiConfig, type ModelCatalog, isWorkspaceRoute } from './types';
import { on } from './view';
import type { ViewRoute } from './router';
import type { ModelManagement } from './model-management';
import type { ObsIntegration } from './obs-integration';
import type { RoutingWizard } from './routing-wizard';
import { call, type AppActions } from './app-actions';
import { normalizeError } from './error-report';
import type { WindowActions } from './window-actions';
import type { AppState } from './app-state';
import { pipelineBusy, configLocked } from './workspace-selectors';
import { syncDraftControls } from './workspace-controls';

function readConfigForm(state: AppState): GuiConfig {
  const current = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
  const formId = (id: string) => state.activeSection === 'settings' ? `settings-${id}` : id;
  const element = <T extends HTMLElement>(id: string): T | null =>
    document.querySelector<T>(`#${formId(id)}`) ?? document.querySelector<T>(`#${id}`);
  const number = (id: string, fallback: number) => Number(element<HTMLInputElement>(id)?.value ?? fallback);
  const selectedDevice = (id: string, fallback: string | null) => {
    const select = element<HTMLSelectElement>(id);
    return select ? select.value || null : fallback;
  };
  const sampleRate = current.inputFormat.sampleRate;
  const channels = current.inputFormat.channels;
  return {
    ...current,
    backend: current.backend,
    speakerId: element<HTMLInputElement>('speakerId')?.valueAsNumber ?? current.speakerId,
    inputFormat: { sampleRate, channels },
    outputFormat: { ...current.outputFormat },
    modelPath: state.snapshot?.config.modelPath ?? null,
    modelDirectory: (element<HTMLInputElement>('modelDirectory')?.value ?? current.modelDirectory)?.trim() || null,
    inputDevice: selectedDevice('inputDevice', current.inputDevice),
    outputDevice: selectedDevice('outputDevice', current.outputDevice),
    blockFrames: current.blockFrames,
    queueBlocks: current.queueBlocks,
    tensorrt: {
      ...current.tensorrt,
      profile: document.querySelector<HTMLInputElement>(`input[name="${state.activeSection === 'settings' ? 'settings-' : ''}sessionProfile"]:checked`)?.value ?? current.tensorrt.profile,
    },
    conversion: {
      ...current.conversion,
      pitchSemitones: number('pitch', current.conversion.pitchSemitones),
      autoPitch: { enabled: element<HTMLInputElement>('autoPitchEnabled')?.checked ?? current.conversion.autoPitch.enabled, targetHz: number('autoPitchTarget', current.conversion.autoPitch.targetHz) },
      indexRatio: number('index', current.conversion.indexRatio),
      protect: number('protect', current.conversion.protect),
      rmsMixRate: number('rms', current.conversion.rmsMixRate),
      responseThresholdDb: number('gate', current.conversion.responseThresholdDb ?? -60),
    },
  };
}

interface WorkspaceBindings {
  state: AppState;
  actions: AppActions;
  commands: SessionCommands;
  windowActions: WindowActions;
  routingWizard: RoutingWizard;
  modelManagement: ModelManagement;
  obsIntegration: ObsIntegration;
  render: () => void;
}

export function wireHandlers({ state, actions, commands, windowActions, routingWizard, modelManagement, obsIntegration, render }: WorkspaceBindings): void {
  obsIntegration.wire();
  routingWizard.wire(configLocked(state) || !!state.automaticSaveRequest || state.automaticConfigIsDirty() || state.draftConflict);
  modelManagement.wire(state.busy || pipelineBusy(state) || !!state.snapshot?.audio.active || state.snapshot?.lifecycle==='running' || state.snapshot?.lifecycle==='loading' || state.snapshot?.lifecycle==='stopping');
  const byId = <T extends HTMLElement>(id: string) => document.querySelector<T>(`#${id}`);
  on(byId('diagnosticStart'), 'click', () => byId<HTMLButtonElement>('start')?.click());
  on(byId('diagnosticStop'), 'click', () => byId<HTMLButtonElement>('stop')?.click());
  on(byId('errorAudioRouting'), 'click', () => { state.errorDialogOpen = false; windowActions.navigateTo('audio'); });
  on(byId<HTMLButtonElement>('load'), 'click', commands.loadModel);
  on(byId<HTMLButtonElement>('installModelDependencies'), 'click', commands.installDependencies);
  on(byId<HTMLButtonElement>('clearModelDependencies'), 'click', commands.clearDependencies);
  on(byId<HTMLButtonElement>('registerSharedAcoustic'), 'click', commands.registerSelectedAcoustic);
  for (const kind of ['HuBERT', 'RMVPE'] as const) {
    const hubert = kind === 'HuBERT';
    on(byId<HTMLButtonElement>(hubert ? 'pickHubertDependency' : 'pickRmvpeDependency'), 'click', () => commands.pickDependency(hubert));
  }
  on(byId<HTMLButtonElement>('cancelModelDependencies'), 'click', commands.cancelDependencies);
  on(byId<HTMLInputElement>('modelPath'), 'keydown', (event) => {
    if (event.key === 'Enter') byId<HTMLButtonElement>('load')?.click();
  });
  for (const settings of [false, true]) {
    const directoryField = () => byId<HTMLInputElement>(
      settings || state.activeSection === 'settings' ? 'settings-modelDirectory' : 'modelDirectory',
    );
    on(byId<HTMLButtonElement>(settings ? 'settingsBrowseModels' : 'browseModels'), 'click', () =>
      actions.runAction(async () => {
        const directory = await call<string | null>('pick_model_directory');
        if (!directory) return;
        const input = directoryField();
        if (input) input.value = directory;
        state.modelCatalog = await call<ModelCatalog>('list_models', { path: directory });
        actions.setDraftConfig(readConfigForm(state));
        if (state.modelSelectionPath().trim()) actions.inspectSelectedModel();
      }, settings ? 'settings-browse-models' : 'browse-models'));
    on(byId<HTMLButtonElement>(settings ? 'settingsScanModels' : 'scanModels'), 'click', () =>
      actions.runAction(async () => {
        const directory = directoryField()?.value.trim();
        if (!directory) throw new Error('Model library folder is required');
        state.modelCatalog = await call<ModelCatalog>('list_models', { path: directory });
        actions.setDraftConfig({ ...(state.draftConfig ?? state.snapshot?.config ?? defaultConfig()), modelDirectory: directory });
        if (state.modelSelectionPath().trim()) actions.inspectSelectedModel();
      }, settings ? 'settings-scan-models' : 'scan-models'));
  }
  document.querySelectorAll<HTMLButtonElement>('[data-model-path]').forEach((item) =>
    on(item, 'click', () => {
      const path = item.dataset.modelPath;
      if (!path) return;
      state.selectedModelPath = path;
      actions.inspectSelectedModel();
      render();
    }),
  );
  on(byId<HTMLButtonElement>('unload'), 'click', commands.unloadModel);
  on(byId<HTMLButtonElement>('start'), 'click', commands.startSession);
  on(byId<HTMLButtonElement>('stop'), 'click', commands.stopSession);
  on(byId<HTMLButtonElement>('clearError'), 'click', commands.clearError);
  on(byId<HTMLButtonElement>('showErrorDetails'), 'click', () => {
    state.errorDialogOpen = true;
    render();
  });
  on(byId<HTMLButtonElement>('dismissError'), 'click', () => {
    state.errorDialogOpen = false;
    if (state.localError) state.localError = null;
    render();
  });
  on(byId<HTMLButtonElement>('copyError'), 'click', () => {
    const report = state.localError ?? state.snapshot?.lastError;
    if (!report) return;
    void navigator.clipboard
      ?.writeText(JSON.stringify(report, null, 2))
      .catch(() => undefined);
  });
  on(byId<HTMLButtonElement>('refreshDevices'), 'click', commands.refreshDevices);
  on(byId<HTMLButtonElement>('settingsRefreshDevices'), 'click', commands.refreshDevices);
  on(byId<HTMLButtonElement>('save'), 'click', commands.saveConfiguration);
  on(byId<HTMLButtonElement>('settingsSave'), 'click', commands.saveConfiguration);
  on(byId<HTMLButtonElement>('settingsReset'), 'click', () => {
    if (!state.draftConfig || !state.snapshot || !state.profileIsDirty()) return;
    actions.setDraftConfig({ ...state.draftConfig, tensorrt: { ...state.draftConfig.tensorrt, profile: state.snapshot.config.tensorrt.profile } }, false);
    render();
  });
  on(byId<HTMLButtonElement>('settingsReload'), 'click', () => {
    actions.clearDraftConfig();
    state.localError = null;
    render();
  });
  document.querySelectorAll<HTMLButtonElement>('[data-retry-autosave]').forEach(control => on(control, 'click', () => {
    state.automaticSaveError = null;
    state.automaticSaveState = 'pending';
    state.automaticConflictRetries = 0;
    actions.queueAutomaticSave();
    render();
  }));
  document.querySelectorAll<HTMLButtonElement>('[data-reload-config]').forEach(control => on(control, 'click', () => {
    actions.clearDraftConfig();
    state.automaticSaveState = 'idle';
    render();
  }));
  document.querySelectorAll<HTMLButtonElement>('[data-theme-choice]').forEach((item) =>
    on(item, 'click', () => {
      const choice = item.dataset.themeChoice;
      if (choice === 'system' || choice === 'light' || choice === 'dark') windowActions.setThemePreference(choice);
    }),
  );
  document.querySelectorAll<HTMLButtonElement>('[data-prepare-backend]').forEach((control) => on(control, 'click', commands.prepareTensorRt));

  document.querySelectorAll<HTMLSelectElement>('[data-processing-backend]').forEach((control) => on(control, 'change', () => {
    const backend = control.value === 'auto' ? state.processingBackends?.recommended : state.processingBackends?.backends.find((item) => item.backend === control.value && item.available)?.backend;
    if (!backend) return;
    actions.setDraftConfig({ ...readConfigForm(state), backend, backendAuto: control.value === 'auto' });
    render();
  }));
  document.querySelectorAll<HTMLSelectElement>('[data-directml-device]').forEach((control) => on(control, 'change', () => {
    const id = control.value === 'auto' ? null : control.value;
    if (id && !state.processingBackends?.backends.find(item => item.backend === 'directMl')?.devices.some(device => device.id === id && device.available)) return;
    actions.setDraftConfig({ ...readConfigForm(state), directmlDeviceId: id });
    render();
  }));
  document.querySelectorAll<HTMLInputElement | HTMLSelectElement>('[data-cpu-setting]').forEach((control) => on(control, 'change', () => {
    if (configLocked(state)) return;
    const config = readConfigForm(state);
    const key = control.dataset.cpuSetting;
    const cpu = { ...config.cpu };
    if (key === 'threads' || key === 'spinWaitUs') cpu[key] = Number(control.value);
    else if (key === 'pinToPerformanceCores' || key === 'profile') cpu[key] = (control as HTMLInputElement).checked;
    else return;
    actions.setDraftConfig({ ...config, cpu });
    render();
  }));
  document.querySelectorAll<HTMLInputElement>('[data-model-speaker]').forEach((control) => on(control, 'change', () => {
    if (configLocked(state)) return;
    actions.setDraftConfig({ ...readConfigForm(state), speakerId: control.valueAsNumber });
    render();
  }));
  document.querySelectorAll<HTMLInputElement>('[data-backend-path]').forEach((control) => on(control, 'input', () => {
    const config = readConfigForm(state);
    const value = control.value.trim() || null;
    const key = control.dataset.backendPath;
    if (key === 'artifacts') {
      config.tensorrt.artifactsPath = value;
      config.tensorrtArtifactsPath = value;
      state.customTensorRtArtifactsForPath = value ? state.modelSelectionPath().trim() || null : null;
    } else if (key === 'hubert') config.tensorrt.hubertSource = value;
    else if (key === 'rmvpe') config.tensorrt.rmvpeSource = value;
    else if (key === 'dmlSources') config.directmlSourcesPath = value;
    actions.setDraftConfig(config);
    syncDraftControls(state);
  }));
  document.querySelectorAll<HTMLButtonElement>('[data-refresh-backends]').forEach((control) => on(control, 'click', commands.refreshBackends));
  on(byId<HTMLButtonElement>('demo'), 'click', commands.testBlock);
  const sliderFields: ReadonlyArray<readonly [string, string, number]> = [
    ['pitch', 'pitchValue', 1],
    ['index', 'indexValue', 2],
    ['protect', 'protectValue', 2],
    ['rms', 'rmsValue', 2],
    ['gate', 'gateValue', 1],
  ];
  for (const [id, outputId, digits] of sliderFields)
    on(byId<HTMLInputElement>(id), 'input', (event) => {
      const value = Number((event.target as HTMLInputElement).value);
      const output = byId<HTMLOutputElement>(outputId);
      if (output) {
        output.value = id === 'gate'
          ? (value <= -60 ? 'Off' : `${Number.isInteger(value) ? value.toFixed(0) : Math.max(-59.9, value).toFixed(1)} dB`)
          : value.toFixed(digits) + (id === 'pitch' ? ' st' : '');
      }
      actions.setDraftConfig(readConfigForm(state));
      syncDraftControls(state);
    });
  on(byId<HTMLInputElement>('autoPitchEnabled'), 'change', () => {
    actions.setDraftConfig(readConfigForm(state));
    render();
  });
  on(byId<HTMLInputElement>('autoPitchTarget'), 'change', () => {
    actions.setDraftConfig(readConfigForm(state));
    syncDraftControls(state);
  });
  document.querySelectorAll<HTMLButtonElement>('[data-pitch-target]').forEach((item) =>
    on(item, 'click', () => {
      const target = byId<HTMLInputElement>('autoPitchTarget');
      if (target && item.dataset.pitchTarget !== undefined) target.value = item.dataset.pitchTarget;
      actions.setDraftConfig(readConfigForm(state));
      render();
    }),
  );
  on(byId<HTMLButtonElement>('recalibratePitch'), 'click', () => {
    void call('recalibrate_pitch')
      .then(() => {
        if (state.localError) {
          state.localError = null;
          render();
        }
      })
      .catch((error) => {
        state.localError = normalizeError(error);
        render();
      });
  });
  ['modelDirectory', 'inputDevice', 'outputDevice'].forEach((id) =>
    on(byId<HTMLInputElement | HTMLSelectElement>(id), 'change', () => {
      actions.setDraftConfig(readConfigForm(state));
      syncDraftControls(state);
    }),
  );
  document.querySelectorAll<HTMLInputElement>('[data-session-profile]').forEach((item) =>
    on(item, 'change', () => {
      actions.setDraftConfig(readConfigForm(state), false);
      render();
    }),
  );
  ['modelDirectory', 'settings-modelDirectory'].forEach((id) =>
    on(byId<HTMLInputElement>(id), 'input', () => {
      actions.setDraftConfig(readConfigForm(state));
      syncDraftControls(state);
    }),
  );
  for (const event of ['input', 'change'] as const)
    on(byId<HTMLInputElement>('modelPath'), event, (event) => {
      state.selectedModelPath = (event.target as HTMLInputElement).value;
      actions.inspectSelectedModel();
      syncDraftControls(state);
    });
  ['settings-modelDirectory', 'settings-inputDevice', 'settings-outputDevice'].forEach((id) =>
    on(byId<HTMLInputElement | HTMLSelectElement>(id), 'change', () => {
      actions.setDraftConfig(readConfigForm(state));
      render();
    }),
  );
  document.querySelectorAll<HTMLButtonElement>('[data-section]').forEach((item) =>
    on(item, 'click', () => {
      const route = item.dataset.section;
      if (route && (route === 'settings' || isWorkspaceRoute(route))) windowActions.navigateTo(route as ViewRoute);
    }),
  );
  document.querySelectorAll<HTMLButtonElement>('[data-route]').forEach((item) =>
    on(item, 'click', () => {
      const route = item.dataset.route;
      if (route && (route === 'settings' || isWorkspaceRoute(route))) windowActions.navigateTo(route as ViewRoute);
    }),
  );
  const cycleTheme = () => {
    windowActions.setThemePreference(state.themePreference === 'system' ? 'dark' : state.themePreference === 'dark' ? 'light' : 'system');
  };
  on(byId<HTMLButtonElement>('themeButton'), 'click', cycleTheme);
  on(byId<HTMLButtonElement>('settingsTheme'), 'click', cycleTheme);
  on(byId<HTMLButtonElement>('settingsStudio'), 'click', () => windowActions.navigateTo('studio'));
  on(byId<HTMLButtonElement>('openInspect'), 'click', actions.openInspector);
  on(byId<HTMLButtonElement>('minimizeWindow'), 'click', () => void windowActions.windowCommand('minimize'));
  on(byId<HTMLButtonElement>('maximizeWindow'), 'click', () => void windowActions.windowCommand('maximize'));
  on(byId<HTMLButtonElement>('closeWindow'), 'click', () => void windowActions.windowCommand('close'));
}
