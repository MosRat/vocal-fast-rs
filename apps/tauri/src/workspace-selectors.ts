import { samePath } from './format';
import { defaultConfig, type GuiConfig, type ModelDependencyStatus } from './types';
import { preparationActive } from './preparation-progress';
import { resolvedBackend } from './processing-backend';
import { dependencyGateRequiredForSelection } from './dependency-policy';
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

/** Whether loading the currently selected model requires a complete VFRM bundle. */
export function dependencyGateRequired(state: AppState, config?: GuiConfig): boolean {
  const cfg = config ?? state.draftConfig ?? state.snapshot?.config ?? defaultConfig();
  const backend = resolvedBackend(cfg, state.processingBackends);
  const selected = state.modelSelectionPath().trim();
  const explicitCustom = !!state.customTensorRtArtifactsForPath && samePath(selected, state.customTensorRtArtifactsForPath);
  return dependencyGateRequiredForSelection(
    selected,
    state.snapshot?.config.modelPath,
    cfg,
    explicitCustom,
    backend,
  );
}

export function modelSelectionLabel(state: AppState): string {
  const path = state.modelSelectionPath().trim();
  if (!path) return 'Choose a model to load';
  const components = state.selectedComponents();
  if (components?.synth.present === false) {
    if (components.hubert.present) return 'HuBERT weight · register as shared acoustic below';
    if (components.rmvpe.present) return 'RMVPE weight · register as shared acoustic below';
    return 'Acoustic component · choose a voice model to load';
  }
  if (state.modelInspectionError && (state.effectiveHubertSource() || state.effectiveRmvpeSource())) {
    return 'Acoustic source incompatible · reset or choose another';
  }
  if (dependencyGateRequired(state) && state.modelDependencyStatus && state.modelDependencyStatus.phase !== 'ready') {
    if (state.modelDependencyStatus.phase === 'binding' && state.modelDependencyStatus.jobId === 0) {
      return 'Shared HuBERT and RMVPE ready · click Prepare and continue';
    }
    return 'Set up HuBERT and RMVPE to continue';
  }
  return state.snapshot?.model && samePath(path, state.snapshot.config.modelPath)
    ? state.snapshot.engine ? 'Loaded' : 'Model loaded · prepare plans'
    : 'Selected · click Load';
}

export function dependencyActive(status: ModelDependencyStatus | null): boolean {
  return !!status && status.jobId > 0 && ['queued', 'listing', 'downloading', 'binding', 'cancelling'].includes(status.phase);
}
