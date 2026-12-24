import type { AppState } from './app-state';
import { call, type AppActions } from './app-actions';
import { backendAvailable, backendLoadSelection, backendSelectionChanged, resolvedBackend } from './processing-backend';
import { samePath } from './format';
import { dependencyGateRequired } from './workspace-selectors';
import { decideDependencyInstallAction, decidePostRefreshRetryAction } from './dependency-policy';
import { defaultConfig, type AudioDeviceCatalog, type ModelArtifactInspection, type ModelDependencyStatus, type ProcessingBackendCatalog, type Snapshot } from './types';

export function createSessionCommands(state: AppState, actions: AppActions, render: () => void) {
  function loadSelectionFor(path: string, config: ReturnType<typeof defaultConfig>, backendChanged: boolean) {
    const explicitCustomArtifacts = !!state.customTensorRtArtifactsForPath && samePath(path, state.customTensorRtArtifactsForPath);
    return (backendChanged || explicitCustomArtifacts)
      ? backendLoadSelection(config, state.processingBackends, state.draftRevision ?? state.snapshot?.configRevision ?? 0, explicitCustomArtifacts)
      : null;
  }

  function loadModel() {
    const config = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
    const backendChanged = backendSelectionChanged(config, state.snapshot?.config ?? defaultConfig(), state.processingBackends);
    void actions.runAction(async () => {
      const path = state.modelSelectionPath().trim();
      if (!path) throw new Error('Model path is required');
      if (!backendAvailable(config, state.processingBackends)) throw new Error('The selected processing backend is unavailable. Refresh devices or choose another implementation.');
      let resolved = path;
      if (dependencyGateRequired(state, config)) {
        const dependencies = await call<ModelDependencyStatus>('inspect_model_dependencies', actions.dependencyRequest(path));
        state.acceptDependencyStatus(dependencies, performance.now());
        if (dependencies.phase !== 'ready') {
          render();
          return state.snapshot;
        }
        resolved = dependencies.resolvedModelPath ?? path;
      }
      const loaded = await call<Snapshot>('load_model', {
        path: resolved,
        selection: loadSelectionFor(path, config, backendChanged),
      });
      state.selectedModelPath = undefined;
      state.customTensorRtArtifactsForPath = null;
      try {
        const inspected = await call<ModelArtifactInspection>('inspect_model_artifact', { path: resolved });
        state.modelInspection = { ...inspected, selectionPath: resolved };
        state.modelInspectionError = null;
      } catch {
        /* Component metadata can refresh on demand. */
      }
      return loaded;
    }, 'load-model', false, backendChanged || resolvedBackend(config, state.processingBackends) === 'tensorRtRtx');
  }

  function installDependencies() {
    actions.runAction(async () => {
      const path = state.modelSelectionPath().trim();
      if (!path) throw new Error('Model path is required');
      const decision = decideDependencyInstallAction(state.modelDependencyStatus?.phase);
      if (decision === 'refresh-then-retry') {
        const refreshed = await actions.refreshDependencies(path);
        if (!refreshed) return state.snapshot;
        const outcome = decidePostRefreshRetryAction(refreshed.phase);
        if (outcome === 'load') {
          const config = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
          const backendChanged = backendSelectionChanged(config, state.snapshot?.config ?? defaultConfig(), state.processingBackends);
          const resolved = refreshed.resolvedModelPath ?? path;
          const loaded = await call<Snapshot>('load_model', {
            path: resolved,
            selection: loadSelectionFor(path, config, backendChanged),
          });
          state.selectedModelPath = undefined;
          state.customTensorRtArtifactsForPath = null;
          return loaded;
        }
        if (outcome === 'bind') {
          return actions.prepareDependenciesAndLoad(path, false);
        }
        // Never grant download authorization implicitly on retry; let the user
        // click "Download and continue" after seeing the refreshed consent card.
        render();
        return state.snapshot;
      }
      return actions.prepareDependenciesAndLoad(path, decision === 'download');
    }, 'install-model-dependencies', false, true);
  }

  function pickDependency(hubert: boolean) {
    return actions.runAction(async () => {
      const inspection = state.dependencyInspectionSequence;
      const model = state.modelSelectionPath().trim();
      const path = await call<string | null>('pick_model_file', { kind: 'acoustic' });
      if (path && inspection === state.dependencyInspectionSequence && samePath(model, state.modelSelectionPath())) {
        const prevDep = hubert ? state.dependencyHubertSource : state.dependencyRmvpeSource;
        const prevShared = hubert ? state.sharedHubertSource : state.sharedRmvpeSource;
        if (hubert) {
          state.dependencyHubertSource = path;
          state.sharedHubertSource = path;
        } else {
          state.dependencyRmvpeSource = path;
          state.sharedRmvpeSource = path;
        }
        try {
          const dependencies = await call<ModelDependencyStatus>('inspect_model_dependencies', actions.dependencyRequest(model));
          if (inspection === state.dependencyInspectionSequence && samePath(model, state.modelSelectionPath())) {
            state.modelInspectionError = null;
            state.acceptDependencyStatus(dependencies, performance.now());
            render();
          }
        } catch (error) {
          // Restore previous sources so an invalid pick (e.g., RMVPE picked as
          // HuBERT, or v2-only HuBERT for a v1 voice) never corrupts shared
          // state or hides recovery controls.
          if (hubert) {
            state.dependencyHubertSource = prevDep;
            state.sharedHubertSource = prevShared;
          } else {
            state.dependencyRmvpeSource = prevDep;
            state.sharedRmvpeSource = prevShared;
          }
          throw error;
        }
      }
      return state.snapshot;
    }, hubert ? 'pick-hubert-dependency' : 'pick-rmvpe-dependency');
  }

  function clearDependencies() {
    return actions.runAction(async () => {
      state.dependencyHubertSource = null;
      state.dependencyRmvpeSource = null;
      state.sharedHubertSource = null;
      state.sharedRmvpeSource = null;
      await actions.refreshDependencies();
      return state.snapshot;
    }, 'clear-model-dependencies');
  }

  function registerSelectedAcoustic() {
    const path = state.modelSelectionPath().trim();
    const components = state.selectedComponents();
    if (!path || !components || components.synth.present) return;
    if (components.hubert.present) state.sharedHubertSource = path;
    if (components.rmvpe.present) state.sharedRmvpeSource = path;
    render();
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
        state.acceptDependencyStatus(status, performance.now());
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
      state.customTensorRtArtifactsForPath = null;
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
      const form = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
      if (state.draftConflict) throw new Error('Configuration changed in another window. Reload before building.');
      const path = state.modelSelectionPath().trim();
      if (!path) throw new Error('Choose a voice model before building plans.');
      const prepared = await call<Snapshot>('prepare_tensorrt_pipeline', {
        request: {
          expectedRevision: state.snapshot?.configRevision ?? 0,
          modelPath: path,
          hubertSource: form.tensorrt.hubertSource,
          rmvpeSource: form.tensorrt.rmvpeSource,
          cacheDirectory: form.tensorrt.cacheDirectory,
        },
      });
      state.selectedModelPath = undefined;
      state.customTensorRtArtifactsForPath = null;
      return prepared;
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
    clearDependencies,
    registerSelectedAcoustic,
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
