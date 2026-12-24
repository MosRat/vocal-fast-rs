import { runningInTauri } from './native-window';
import { invoke } from '@tauri-apps/api/core';
import { samePath } from './format';
import { defaultConfig, type GuiConfig, type ModelArtifactInspection, type ModelDependencyStatus, type Snapshot, type PreparationStatus } from './types';
import { automaticConfig, reconcileConfigDraft, sameConfig } from './config-draft';
import { normalizeError } from './error-report';
import { backendLoadSelection, backendSelectionChanged } from './processing-backend';
import { validateCpuConfig } from './cpu-policy';
import { validateSpeakerId } from './speaker-policy';
import { observePreparation } from './preparation-progress';
import type { AppState } from './app-state';
import { configLocked, conversionLocked, dependencyActive } from './workspace-selectors';

const AUTO_SAVE_DELAY_MS = 350;
const MIN_ACTION_GAP_MS = 240;
export const call = <T>(command: string, args?: Record<string, unknown>) => invoke<T>(command, args);

export function createAppActions(state: AppState, render: () => void, scheduleRender: () => void) {
  function setDraftConfig(next: GuiConfig, automatic = true): void {
    const base = state.snapshot?.config ?? defaultConfig();
    if (sameConfig(next, base) && !state.automaticSaveRequest) {
      clearDraftConfig();
      return;
    }
    state.stageDraft(next);
    if (automatic) {
      state.automaticSaveError = null;
      state.automaticConflictRetries = 0;
      state.automaticSaveState = state.automaticSaveRequest ? 'saving' : 'pending';
      queueAutomaticSave();
    }
    scheduleRender();
  }

  function clearDraftConfig(): void {
    state.resetDraft();
    window.clearTimeout(state.automaticSaveTimer);
    state.automaticSaveTimer = undefined;
  }

  function canAutoSaveNow(): boolean {
    const running = state.snapshot?.lifecycle === 'running' || !!state.snapshot?.audio.active;
    return running ? !conversionLocked(state) : !configLocked(state);
  }

  function queueAutomaticSave(): void {
    window.clearTimeout(state.automaticSaveTimer);
    state.automaticSaveTimer = undefined;
    if (!state.automaticConfigIsDirty()) {
      if (!state.automaticSaveRequest && state.automaticSaveState !== 'idle') state.automaticSaveState = 'saved';
      return;
    }
    if (!runningInTauri() || state.automaticSaveRequest || state.automaticSaveState === 'failed' || state.draftConflict || !canAutoSaveNow()) return;
    state.automaticSaveState = 'pending';
    state.automaticSaveTimer = window.setTimeout(() => { void saveAutomaticConfig(); }, AUTO_SAVE_DELAY_MS);
  }

  async function saveAutomaticConfig(): Promise<void> {
    state.automaticSaveTimer = undefined;
    if (!state.snapshot || !state.draftConfig || state.automaticSaveRequest || state.draftConflict || !canAutoSaveNow() || !state.automaticConfigIsDirty()) return;
    const running = state.snapshot.lifecycle === 'running' || !!state.snapshot.audio.active;
    const config = automaticConfig(state.draftConfig, state.snapshot.config);
    const validation = validateConfig(config);
    if (validation) {
      state.automaticSaveError = { code: 'invalid_config', message: validation, recoverable: true };
      state.automaticSaveState = 'failed';
      render();
      return;
    }
    state.automaticSaveRequest = { config, revision: state.snapshot.configRevision };
    state.automaticSaveState = 'saving';
    render();
    try {
      const updated = running
        ? await call<Snapshot>('update_live_conversion', { conversion: config.conversion, expectedRevision: state.automaticSaveRequest.revision })
        : await call<Snapshot>('update_config', { config, expectedRevision: state.automaticSaveRequest.revision });
      acceptSnapshot(updated);
      state.automaticSaveState = 'saved';
      state.automaticSaveError = null;
      state.savedFeedbackUntil = performance.now() + 2600;
      window.clearTimeout(state.savedFeedbackTimer);
      state.savedFeedbackTimer = window.setTimeout(scheduleRender, 2600);
    } catch (error) {
      const report = normalizeError(error);
      // A disjoint edit can win the revision race before its Channel snapshot arrives.
      // Rebase once; repeated or overlapping conflicts require the user's attention.
      if (report.code === 'config_conflict' && state.automaticConflictRetries++ < 1) {
        try { acceptSnapshot(await call<Snapshot>('get_snapshot')); } catch { /* Preserve the last usable draft. */ }
        if (!state.draftConflict) state.automaticSaveState = 'pending';
        else { state.automaticSaveError = report; state.automaticSaveState = 'failed'; }
      } else { state.automaticSaveError = report; state.automaticSaveState = 'failed'; }
    } finally {
      state.automaticSaveRequest = null;
      queueAutomaticSave();
      render();
    }
  }

  function dependencyRequest(path: string, allowDownload = false): Record<string, unknown> {
    const config = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
    return {
      request: {
        modelPath: path,
        libraryDirectory: config.modelDirectory,
        cacheDirectory: null,
        allowDownload,
        hubertSource: state.effectiveHubertSource(),
        rmvpeSource: state.effectiveRmvpeSource(),
        metadataOnly: false,
      },
    };
  }

  async function refreshDependencies(path?: string): Promise<ModelDependencyStatus | null> {
    const target = (path ?? state.modelSelectionPath()).trim();
    if (!target || !runningInTauri()) return null;
    const dependencySequence = ++state.dependencyInspectionSequence;
    try {
      const dependencies = await call<ModelDependencyStatus>('inspect_model_dependencies', dependencyRequest(target));
      if (dependencySequence !== state.dependencyInspectionSequence || !samePath(state.modelSelectionPath(), target)) {
        return null;
      }
      state.modelInspectionError = null;
      state.acceptDependencyStatus(dependencies, performance.now());
      render();
      return dependencies;
    } catch (error) {
      if (dependencySequence !== state.dependencyInspectionSequence || !samePath(state.modelSelectionPath(), target)) {
        return null;
      }
      if (!state.effectiveHubertSource() && !state.effectiveRmvpeSource()) {
        state.modelDependencyStatus = null;
      }
      state.modelInspectionError = normalizeError(error).message;
      render();
      return null;
    }
  }

  function inspectSelectedModel(): void {
    window.clearTimeout(state.inspectionTimer);
    const { sequence, dependencySequence } = state.beginModelInspection();
    const path = state.modelSelectionPath().trim();
    if (!path || !runningInTauri()) return;
    state.inspectionTimer = window.setTimeout(() => {
      void call<ModelArtifactInspection>('inspect_model_artifact', { path })
        .then(async (result) => {
          if (sequence !== state.inspectionSequence || !samePath(state.modelSelectionPath(), path)) return;
          state.modelInspection = { ...result, selectionPath: path };
          state.modelInspectionError = null;
          if (!result.components.synth.present) {
            state.modelDependencyStatus = null;
            render();
            return;
          }
          render();
          try {
            const dependencies = await call<ModelDependencyStatus>('inspect_model_dependencies', dependencyRequest(path));
            if (dependencySequence !== state.dependencyInspectionSequence || !samePath(state.modelSelectionPath(), path)) return;
            state.acceptDependencyStatus(dependencies, performance.now());
            render();
          } catch (error) {
            if (dependencySequence !== state.dependencyInspectionSequence || !samePath(state.modelSelectionPath(), path)) return;
            if (!state.effectiveHubertSource() && !state.effectiveRmvpeSource()) {
              state.modelDependencyStatus = null;
            }
            state.modelInspectionError = normalizeError(error).message;
            render();
          }
        })
        .catch(error => {
          if (sequence !== state.inspectionSequence || !samePath(state.modelSelectionPath(), path)) return;
          state.modelInspectionError = normalizeError(error).message;
          render();
        });
    }, 300);
  }

  function acceptSnapshot(next: Snapshot): void {
    if (!state.acceptSnapshot(next)) return;
    if (state.draftConfig && !state.configIsDirty()) clearDraftConfig();
    acceptPreparation(next.preparation);
    if (state.automaticSaveTimer === undefined) queueAutomaticSave();
  }

  function acceptPreparation(status: PreparationStatus | undefined): void {
    if (!status || !state.acceptPreparation(status, performance.now())) return;
    observePreparation(status);
  }

  function validateConfig(config: GuiConfig): string | null {
    const cpuError = validateCpuConfig(config.cpu);
    if (cpuError) return cpuError;
    const speakerError = validateSpeakerId(config.speakerId, samePath(state.modelSelectionPath(), config.modelPath) ? state.selectedComponents()?.speakerCount : null);
    if (speakerError) return speakerError;
    const numbers: ReadonlyArray<readonly [string, number, number, number]> = [
      ['sample rate', config.inputFormat.sampleRate, 8_000, 192_000],
      ['channels', config.inputFormat.channels, 1, 8],
      ['block frames', config.blockFrames, 1, 8_192],
      ['queue depth', config.queueBlocks, 1, 64],
      ['pitch shift', config.conversion.pitchSemitones, -24, 24],
      ['automatic pitch target', config.conversion.autoPitch.targetHz, 50, 1200],
      ['index ratio', config.conversion.indexRatio, 0, 1],
      ['unvoiced protect', config.conversion.protect, 0, 1],
      ['RMS mix', config.conversion.rmsMixRate, 0, 1],
      ['silence gate', config.conversion.responseThresholdDb ?? -60, -60, 0],
    ];
    for (const [label, value, minimum, maximum] of numbers) {
      if (!Number.isFinite(value) || value < minimum || value > maximum) {
        return `${label} must be between ${minimum} and ${maximum}.`;
      }
    }
    if (!Number.isInteger(config.inputFormat.sampleRate)
      || !Number.isInteger(config.inputFormat.channels)
      || !Number.isInteger(config.blockFrames)
      || !Number.isInteger(config.queueBlocks)) {
      return 'Sample rate, channels, block frames, and queue depth must be whole numbers.';
    }
    return null;
  }

  function openInspector(): void {
    void runAction(
      async () => {
        if (!runningInTauri()) {
          throw new Error('The native WebView inspector is available in the desktop app.');
        }
        await call('open_devtools');
      },
      'open-devtools',
    );
  }

  async function runAction(action: () => Promise<unknown>, key = 'command', applyDraft = false, backendChange = false): Promise<void> {
    const now = performance.now();
    if (state.busy || state.automaticSaveRequest || now - (state.lastActionAt.get(key) ?? -Infinity) < MIN_ACTION_GAP_MS) return;
    state.lastActionAt.set(key, now);
    const previousSnapshot = state.snapshot;
    const previousConflict = state.draftConflict;
    state.busy = true;
    window.clearTimeout(state.automaticSaveTimer);
    state.automaticSaveTimer = undefined;
    state.activeAction = key;
    state.actionStartedAt = performance.now();
    state.actionPreparationId = state.preparationStatus?.operationId ?? 0;
    state.localError = null;
    render();
    try {
      const result = await action();
      if (isSnapshot(result)) {
        if (state.snapshot && result.configRevision < state.snapshot.configRevision) return;
        const preserved = !applyDraft && state.draftConfig && previousSnapshot
          ? reconcileConfigDraft(state.draftConfig, previousSnapshot, result, state.draftRevision, previousConflict, backendChange)
          : null;
        state.snapshot = result;
        state.diagnosticsHistory.observe(result.audio, performance.now());
        acceptPreparation(result.preparation);
        if (preserved) {
          state.draftConfig = preserved.config;
          state.draftRevision = preserved.revision;
          state.draftBaseConfig = result.config;
          state.draftConflict = preserved.conflict;
          if (!state.configIsDirty()) clearDraftConfig();
        } else {
          clearDraftConfig();
        }
      }
    } catch (error) {
      state.localError = normalizeError(error);
    } finally {
      state.busy = false;
      state.activeAction = null;
      queueAutomaticSave();
      render();
    }
  }

  function isSnapshot(value: unknown): value is Snapshot {
    return typeof value === 'object' && value !== null && 'lifecycle' in value && 'configRevision' in value;
  }

  async function waitForDependency(jobId: number): Promise<ModelDependencyStatus> {
    let lastSignature = '';
    for (;;) {
      const pushed = state.modelDependencyStatus;
      if (pushed && pushed.jobId === jobId && !dependencyActive(pushed)) {
        return pushed;
      }
      await new Promise<void>(resolve => window.setTimeout(resolve, 500));
      const latest = state.modelDependencyStatus;
      if (latest && latest.jobId === jobId && !dependencyActive(latest)) {
        return latest;
      }
      // Backend push events update state.modelDependencyStatus immediately;
      // only fall back to an IPC poll when no push event arrived for >= 2.5 s.
      if (performance.now() - state.lastDependencyEventAt < 2500) {
        continue;
      }
      const status = await call<ModelDependencyStatus>('get_model_dependency_status');
      if (status.jobId !== jobId) throw new Error('Dependency operation was replaced by another request');
      if (!state.acceptDependencyStatus(status, performance.now())) {
        if (state.modelDependencyStatus?.jobId === jobId && state.modelDependencyStatus.revision > status.revision) continue;
        throw new Error('Dependency operation cancelled or selection changed');
      }
      const signature = `${status.phase}:${status.downloadedBytes}:${status.totalBytes ?? ''}:${status.message}`;
      if (signature !== lastSignature) {
        lastSignature = signature;
        scheduleRender();
      }
      if (!dependencyActive(status)) return status;
    }
  }

  async function prepareDependenciesAndLoad(path: string, allowDownload: boolean): Promise<Snapshot> {
    const started = await call<ModelDependencyStatus>('start_model_dependency_install', dependencyRequest(path, allowDownload));
    state.acceptDependencyStatus(started, performance.now());
    render();
    const finished = dependencyActive(started) ? await waitForDependency(started.jobId) : started;
    const current = state.modelDependencyStatus;
    if (finished.phase !== 'ready' || !finished.resolvedModelPath
      || (current?.jobId === finished.jobId && (current.phase === 'cancelled' || current.phase === 'cancelling'))
      || !samePath(state.modelSelectionPath(), path)) {
      throw new Error(finished.error?.message ?? finished.message);
    }
    const resolved = finished.resolvedModelPath;
    const config = state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
    const backendChanged = backendSelectionChanged(config, state.snapshot?.config ?? defaultConfig(), state.processingBackends);
    const loaded = await call<Snapshot>('load_model', {
      path: resolved,
      selection: backendChanged ? backendLoadSelection(config, state.processingBackends, state.draftRevision ?? state.snapshot?.configRevision ?? 0) : null,
    });
    state.selectedModelPath = undefined;
    try {
      const inspected = await call<ModelArtifactInspection>('inspect_model_artifact', { path: resolved });
      state.modelInspection = { ...inspected, selectionPath: resolved };
      state.modelInspectionError = null;
    } catch {
      /* Snapshot already committed; component metadata can refresh on demand. */
    }
    return loaded;
  }

  return { setDraftConfig, clearDraftConfig, queueAutomaticSave, dependencyRequest, refreshDependencies, inspectSelectedModel, acceptSnapshot, acceptPreparation, validateConfig, openInspector, runAction, prepareDependenciesAndLoad };
}

export type AppActions = ReturnType<typeof createAppActions>;
