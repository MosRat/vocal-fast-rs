import { runningInTauri } from './native-window';
import { samePath } from './format';
import { defaultConfig, type ModelCatalog, type Snapshot } from './types';
import { navigate as commitRoute } from './router';
import { ModelManagement } from './model-management';
import { ObsIntegration } from './obs-integration';
import { RoutingWizard } from './routing-wizard';
import { call, type AppActions } from './app-actions';
import type { WindowActions } from './window-actions';
import type { AppState } from './app-state';
import { configLocked } from './workspace-selectors';

export function createWorkspaceTools(state: AppState, actions: AppActions, windowActions: WindowActions,
  render: () => void, scheduleRender: () => void) {
  const routingWizard = new RoutingWizard({
    invoke: call, native: runningInTauri, changed: scheduleRender,
    config: () => state.snapshot?.config ?? defaultConfig(), revision: () => state.snapshot?.configRevision ?? 0,
    devices: catalog => { state.devices = catalog; }, studio: () => windowActions.navigateTo('studio'),
    completed: result => { actions.acceptSnapshot(result.snapshot); state.devices = result.view.devices; },
    perform: async work => {
      if (configLocked(state) || state.automaticSaveRequest || state.automaticConfigIsDirty() || state.draftConflict) {
        throw new Error('Stop the stream and finish saving settings before configuring audio routing.');
      }
      state.busy = true;
      window.clearTimeout(state.automaticSaveTimer); state.automaticSaveTimer = undefined;
      render();
      try {
        return await work();
      } catch (error) {
        // On a failed external transaction the backend may have rolled back with
        // a newer config revision. Rebase before resuming endpoint autosave.
        try { actions.acceptSnapshot(await call<Snapshot>('get_snapshot')); } catch { /* Event channel also resynchronizes. */ }
        throw error;
      } finally {
        state.busy = false; actions.queueAutomaticSave(); render();
      }
    },
  });
  const modelManagement = new ModelManagement({
    invoke: call,
    changed: () => scheduleRender(),
    native: runningInTauri,
    completeBundle: () => state.modelCatalog?.entries.find(entry => entry.components.automaticTensorRt)?.path
      ?? (state.selectedComponents()?.automaticTensorRt ? state.modelSelectionPath() || null : null),
    config: () => state.draftConfig ?? state.snapshot?.config ?? defaultConfig(),
    selected: path => {
      state.selectedModelPath = path;
      actions.inspectSelectedModel();
      commitRoute('studio', () => {
        state.activeSection = 'studio';
        render();
      });
    },
    completed: async directory => {
      if (!directory) return;
      const currentDirectory = (state.draftConfig ?? state.snapshot?.config ?? defaultConfig()).modelDirectory;
      if (!currentDirectory || samePath(currentDirectory, directory)) {
        state.modelCatalog = await call<ModelCatalog>('list_models', { path: directory });
        if (!currentDirectory && !state.snapshot?.audio.active && state.snapshot?.lifecycle !== 'running') {
          actions.setDraftConfig({ ...state.draftConfig ?? state.snapshot?.config ?? defaultConfig(), modelDirectory: directory });
        }
      }
      scheduleRender();
    },
  });
  const obsIntegration = new ObsIntegration({
    invoke: call,
    native: runningInTauri,
    changed: scheduleRender,
  });
  return { routingWizard, modelManagement, obsIntegration };
}
