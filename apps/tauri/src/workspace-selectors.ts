import { samePath } from './format';
import type { ModelDependencyStatus } from './types';
import { preparationActive } from './preparation-progress';
import type { AppState } from './app-state';

export function pipelineBusy(state: AppState): boolean {
  return preparationActive(state.preparationStatus) || state.snapshot?.tensorrtPipeline.phase === 'building' || state.snapshot?.tensorrtPipeline.phase === 'checkingCache';
}

export function configLocked(state: AppState): boolean {
  return state.busy || pipelineBusy(state) || !!state.snapshot?.audio.active || state.snapshot?.lifecycle === 'running'
    || state.snapshot?.lifecycle === 'loading' || state.snapshot?.lifecycle === 'stopping';
}

export function conversionLocked(state: AppState): boolean {
  return state.busy || pipelineBusy(state)
    || state.snapshot?.lifecycle === 'loading' || state.snapshot?.lifecycle === 'stopping';
}

export function modelSelectionLabel(state: AppState): string {
  const path = state.modelSelectionPath().trim();
  if (!path) return 'Choose a model to load';
  if (state.selectedComponents()?.synth.present === false) return 'Acoustic component · choose a voice model to load';
  if (state.modelDependencyStatus && state.modelDependencyStatus.phase !== 'ready') return 'Set up HuBERT and RMVPE to continue';
  return state.snapshot?.model && samePath(path, state.snapshot.config.modelPath)
    ? state.snapshot.engine ? 'Loaded' : 'Model loaded · prepare plans'
    : 'Selected · click Load';
}

export function dependencyActive(status: ModelDependencyStatus | null): boolean {
  return !!status && ['queued', 'listing', 'downloading', 'binding', 'cancelling'].includes(status.phase);
}
