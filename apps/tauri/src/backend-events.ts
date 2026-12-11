import { runningInTauri } from './native-window';
import { Channel } from '@tauri-apps/api/core';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { samePath } from './format';
import type { AudioDeviceCatalog, BackendEvent, BootStatus, ErrorReport, ModelCatalog, ModelDependencyStatus, ProcessingBackendCatalog, Snapshot, StartupResources, PreparationStatus } from './types';
import { initializeWorkspace } from './workspace-startup';
import { normalizeError } from './error-report';
import { BootGate } from './boot-gate';
import { waitForVisible } from './window-visibility';
import type { ModelManagement } from './model-management';
import type { ModelImportStatus } from './model-library-types';
import { dependencyActive } from './workspace-selectors';
import { call, type AppActions } from './app-actions';
import type { AppState } from './app-state';

export function createBackendConnection(state: AppState, actions: AppActions, modelManagement: ModelManagement,
  render: () => void, scheduleRender: () => void, isSplashWindow: () => boolean) {
  const bootGate = new BootGate();
  async function connect(): Promise<void> {
    if (isSplashWindow()) {
      if (!runningInTauri()) return;
      const events = new Channel<BackendEvent>();
      events.onmessage = event => {
        if (event.type === 'boot') {
          state.bootStatus = bootGate.observe(event.payload as BootStatus);
          scheduleRender();
        }
      };
      try {
        state.bootStatus = bootGate.observe(await call<BootStatus>('subscribe_boot', { windowLabel: state.windowLabel, channel: events }));
        render();
      } catch { /* Keep startup feedback visible if the IPC bridge is not ready yet. */ }
      return;
    }
    if (!runningInTauri()) {
      // Keep the Vite/Playwright preview useful without a native IPC bridge.
      render();
      return;
    }
    try {
      await call('harden_webview').catch((error) => {
        // A non-Windows runtime may not expose WebView2 settings. The DOM
        // guards still provide the same interaction policy in that case.
        state.localError = normalizeError(error);
      });
      const events = new Channel<BackendEvent>();
      events.onmessage = (event) => {
        // Import has its own job/revision ordering. A later snapshot delivered by
        // another publisher must not hide a terminal import event arriving late.
        if (event.type === 'modelImport') modelManagement.observe(event.payload as ModelImportStatus);
        if (event.type === 'modelDependency') {
          const next = event.payload as ModelDependencyStatus;
          const current = state.modelDependencyStatus;
          const activeJob = current && current.jobId > 0 && dependencyActive(current);
          // Guard against passive inspect() broadcasts (jobId === 0) or stale
          // revisions clobbering an active download/binding job.
          const stale =
            (activeJob && next.jobId === 0) ||
            (current && next.jobId > 0 && current.jobId > 0 && (next.jobId < current.jobId || (next.jobId === current.jobId && next.revision < current.revision)));
          if (!stale) {
            state.modelDependencyStatus = next;
            state.lastDependencyEventAt = performance.now();
            scheduleRender();
          }
        }
        if (event.sequence <= state.lastEventSequence) return;
        if (state.lastEventSequence !== 0 && event.sequence > state.lastEventSequence + 1) void resyncSnapshot();
        state.lastEventSequence = event.sequence;
        if (event.type === 'boot') state.bootStatus = bootGate.observe(event.payload as BootStatus);
        if (event.type === 'snapshot') {
          actions.acceptSnapshot(event.payload as Snapshot);
          if (!state.snapshot?.lastError) state.localError = null;
        }
        if (event.type === 'preparation') actions.acceptPreparation(event.payload as PreparationStatus);
        if (event.type === 'error') {
          state.localError = event.payload as ErrorReport;
          state.errorDialogOpen = !state.localError.recoverable;
        }
        scheduleRender();
      };
      await initializeWorkspace({
        subscribe: async () => {
          // Register this Channel once; another registration drops its first sender.
          actions.acceptPreparation(await call<PreparationStatus>('subscribe_preparation', { windowLabel: state.windowLabel, channel: events }));
        },
        waitForShell: async () => {
          state.bootStatus = await bootGate.wait(await call<BootStatus>('get_boot_status'));
        },
        snapshot: () => call<Snapshot>('get_snapshot'),
        resources: () => call<StartupResources | null>('get_startup_resources'),
        present: (initial, resources) => {
          actions.acceptSnapshot(initial);
          state.startupResources = resources;
          state.channelConnected = true;
          void modelManagement.initialize();
          if (resources) {
            state.processingBackends = resources.processingBackends;
            state.devices = resources.audioDevices;
            if (resources.savedModel && samePath(state.modelSelectionPath(), resources.savedModel.path))
              state.modelInspection = { path: resources.savedModel.path, selectionPath: resources.savedModel.path, components: resources.savedModel.components };
          }
          performance.mark('vocal-workspace-state-ready');
          render();
        },
        afterPaint: async () => {
          if (state.windowLabel !== 'main') return false;
          const nativeWindow = getCurrentWindow();
          await waitForVisible({ isVisible: () => nativeWindow.isVisible(), observe: callback => nativeWindow.onFocusChanged(callback) });
          await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
          performance.mark('vocal-workspace-first-paint');
          return true;
        },
        restore: async revision => {
          performance.mark('vocal-model-restore-requested');
          await actions.runAction(() => call<Snapshot>('restore_saved_model', { expectedRevision: revision }), 'restore-model');
          performance.mark(state.snapshot?.engine ? 'vocal-model-restore-ready' : 'vocal-model-restore-failed');
          performance.measure('vocal-model-restore-duration', 'vocal-model-restore-requested');
        },
        refreshLibrary: async () => {
          if (!state.startupResources) {
            [state.processingBackends, state.devices] = await Promise.all([
              call<ProcessingBackendCatalog>('list_processing_backends'), call<AudioDeviceCatalog>('list_audio_devices'),
            ]);
          }
          const directory = state.snapshot?.config.modelDirectory;
          if (directory) {
            const catalog = await call<ModelCatalog>('list_models', { path: directory }).catch(() => null);
            if (samePath(directory, state.snapshot?.config.modelDirectory)) state.modelCatalog = catalog;
          }
          if (!state.selectedComponents()) actions.inspectSelectedModel();
          render();
        },
        report: error => { state.localError = normalizeError(error); render(); },
      });
    } catch (error) {
      state.localError = normalizeError(error);
    }
    render();
  }

  async function resyncSnapshot(): Promise<void> {
    if (state.resyncInFlight) return;
    state.resyncInFlight = true;
    try {
      actions.acceptSnapshot(await call<Snapshot>('get_snapshot'));
      render();
    } catch {
      /* Periodic refresh will retry. */
    } finally {
      state.resyncInFlight = false;
    }
  }
  return { connect, resyncSnapshot };
}
