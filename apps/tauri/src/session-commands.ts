import type { AppState } from './app-state';
import { call, type AppActions } from './app-actions';
import { backendAvailable, backendLoadSelection, backendSelectionChanged, resolvedBackend } from './processing-backend';
import { samePath } from './format';
import { defaultConfig, type AudioDeviceCatalog, type ModelDependencyStatus, type ProcessingBackendCatalog, type Snapshot } from './types';

export function createSessionCommands(state: AppState, actions: AppActions, render: () => void) {
  function loadModel() {
    const config = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
    const backendChanged = backendSelectionChanged(config, state.snapshot?.config ?? defaultConfig(), state.processingBackends);
    void actions.runAction(async () => {
      const path = state.modelSelectionPath().trim();
      if (!path) throw new Error('Model path is required');
      if (!backendAvailable(config, state.processingBackends)) throw new Error('The selected processing backend is unavailable. Refresh devices or choose another implementation.');
      const dependencies = await call<ModelDependencyStatus>('inspect_model_dependencies', actions.dependencyRequest(path));
      state.modelDependencyStatus = dependencies;
      if (dependencies.phase !== 'ready') {
        render();
        return state.snapshot;
      }
      const resolved = dependencies.resolvedModelPath ?? path;
      state.selectedModelPath = resolved;
      const loaded = await call<Snapshot>('load_model', {
        path: resolved,
        selection: backendChanged ? backendLoadSelection(config, state.processingBackends, state.draftRevision ?? state.snapshot?.configRevision ?? 0) : null,
      });
      state.selectedModelPath = undefined;
      return loaded;
    }, 'load-model', false, backendChanged || resolvedBackend(config, state.processingBackends) === 'tensorRtRtx');
  }

  function installDependencies() {
    actions.runAction(async () => {
      const path = state.modelSelectionPath().trim();
      if (!path) throw new Error('Model path is required');
      return actions.prepareDependenciesAndLoad(path, true);
    }, 'install-model-dependencies', false, true);
  }

  function pickDependency(hubert: boolean) {
    return actions.runAction(async () => {
      const inspection = state.dependencyInspectionSequence;
      const model = state.modelSelectionPath();
      const path = await call<string | null>('pick_model_file', { kind: 'acoustic' });
      if (path && state.modelDependencyStatus && inspection === state.dependencyInspectionSequence && samePath(model, state.modelSelectionPath())) {
        if (hubert) state.dependencyHubertSource = path;
        else state.dependencyRmvpeSource = path;
        state.modelDependencyStatus = {
          ...state.modelDependencyStatus,
          message: hubert ? 'HuBERT selected; choose RMVPE or download the remaining dependency' : 'RMVPE selected; choose HuBERT or continue',
        };
        render();
      }
      return state.snapshot;
    }, hubert ? 'pick-hubert-dependency' : 'pick-rmvpe-dependency');
  }

  let cancellingDependencies = false;
  function cancelDependencies() {
    const jobId = state.modelDependencyStatus?.jobId;
    if (!jobId || cancellingDependencies) return Promise.resolve();
    // Do NOT route through actions.runAction(): installDependencies() holds
    // state.busy = true while the download is in flight, which would silently
    // drop a runAction()-wrapped cancel click.
    cancellingDependencies = true;
    return call<ModelDependencyStatus>('cancel_model_dependency_install', { jobId })
      .then((status) => {
        state.modelDependencyStatus = status;
        render();
      })
      .catch((error) => {
        state.localError = {
          code: 'dependency_cancel',
          message: error instanceof Error ? error.message : String(error),
          recoverable: true,
        };
        render();
      })
      .finally(() => {
        cancellingDependencies = false;
      });
  }

  function unloadModel() {
    return actions.runAction(async () => {
      const path = state.modelSelectionPath();
      const unloaded = await call<Snapshot>('unload_model');
      state.selectedModelPath = path;
      return unloaded;
    }, 'unload-model');
  }

  function startSession() {
    return actions.runAction(() => call<Snapshot>('start_session'), 'start-session');
  }

  function stopSession() {
    return actions.runAction(() => call<Snapshot>('stop_session'), 'stop-session');
  }

  function clearError() {
    return actions.runAction(async () => {
      if (state.localError) {
        state.localError = null;
        state.errorDialogOpen = false;
        render();
        return state.snapshot;
      }
      state.errorDialogOpen = false;
      return call<Snapshot>('clear_error');
    }, 'clear-error');
  }

  function refreshDevices() {
    return actions.runAction(async () => {
      state.devices = await call<AudioDeviceCatalog>('list_audio_devices');
      return state.devices;
    }, 'refresh-devices');
  }

  function prepareTensorRt() {
    return actions.runAction(async () => {
      const form = state.snapshot?.config ?? defaultConfig();
      if (state.draftConflict) throw new Error('Configuration changed in another window. Reload before building.');
      const path = state.modelSelectionPath().trim();
      if (!path) throw new Error('Choose a voice model before building plans.');
      const saved = await call<Snapshot>('update_config', {
        config: { ...form, modelPath: path },
        expectedRevision: state.draftRevision ?? state.snapshot?.configRevision ?? 0,
      });
      state.snapshot = saved;
      state.diagnosticsHistory.observe(saved.audio, performance.now());
      actions.clearDraftConfig();
      const prepared = await call<Snapshot>('prepare_tensorrt_pipeline', {
        request: {
          expectedRevision: saved.configRevision,
          modelPath: path,
          hubertSource: form.tensorrt.hubertSource,
          rmvpeSource: form.tensorrt.rmvpeSource,
          cacheDirectory: form.tensorrt.cacheDirectory,
        },
      });
      state.snapshot = prepared;
      state.diagnosticsHistory.observe(prepared.audio, performance.now());
      const loaded = await call<Snapshot>('load_model', { path });
      state.selectedModelPath = undefined;
      return loaded;
    }, 'prepare-tensorrt', true);
  }

  function refreshBackends() {
    return actions.runAction(async () => {
      state.processingBackends = await call<ProcessingBackendCatalog>('list_processing_backends', { refresh: true });
      return undefined;
    }, 'refresh-backends');
  }

  function testBlock() {
    return actions.runAction(async () => {
      const rate = state.snapshot?.config.inputFormat.sampleRate ?? 48000;
      const samples = Array.from(
        { length: state.snapshot?.config.blockFrames ?? 480 },
        (_, index) => Math.sin((index * 2 * Math.PI * 440) / rate) * 0.05,
      );
      return call<Snapshot>('process_block', {
        samples,
        sampleRate: rate,
        channels: 1,
        sequence: Date.now(),
      });
    }, 'test-block');
  }

  function saveConfiguration() {
    return actions.runAction(async () => {
      if (!state.snapshot || !state.draftConfig || !state.profileIsDirty()) return;
      const config = { ...state.snapshot.config, tensorrt: { ...state.snapshot.config.tensorrt, profile: state.draftConfig.tensorrt.profile } };
      const validation = actions.validateConfig(config);
      if (validation) throw new Error(validation);
      if (state.draftConflict) throw new Error('Configuration changed in another window. Reload before saving.');
      return call<Snapshot>('update_config', {
        config,
        expectedRevision: state.draftRevision ?? state.snapshot.configRevision,
      });
    }, 'save-config', true);
  }

  return {
    loadModel,
    installDependencies,
    pickDependency,
    cancelDependencies,
    unloadModel,
    startSession,
    stopSession,
    clearError,
    refreshDevices,
    prepareTensorRt,
    refreshBackends,
    testBlock,
    saveConfiguration,
  };
}

export type SessionCommands = ReturnType<typeof createSessionCommands>;
