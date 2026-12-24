import { samePath } from './format.ts';
import type { Backend, DependencyPhase, GuiConfig } from './types.ts';

/**
 * Pure policy for deciding whether loading `selectedPath` requires a complete
 * VFRM bundle (HuBERT + RMVPE). Ensures another voice's inherited TensorRT
 * `artifactsPath` never bypasses setup when switching voices, while allowing
 * explicit user-configured custom TensorRT overrides to survive autosave.
 */
export function dependencyGateRequiredForSelection(
  selectedPath: string,
  loadedPath: string | null | undefined,
  cfg: GuiConfig,
  explicitCustomArtifactsForSelection: boolean,
  backend: Backend,
): boolean {
  if (backend === 'passthrough') return false;
  if (backend === 'directMl' && cfg.directmlSourcesPath?.trim()) return false;
  if (backend === 'tensorRtRtx') {
    const trtArtifacts = (cfg.tensorrt.artifactsPath || cfg.tensorrtArtifactsPath)?.trim();
    if (trtArtifacts) {
      const hasLoadedModel = !!loadedPath?.trim();
      if (explicitCustomArtifactsForSelection || !hasLoadedModel || samePath(selectedPath, loadedPath)) {
        return false;
      }
    }
  }
  return true;
}

export type DependencyInstallDecision = 'download' | 'bind' | 'refresh-then-retry';

/**
 * Grant download authorization ONLY when the user explicitly clicks
 * "Download and continue" on a `needsConsent` prompt. Retrying a failed or
 * cancelled job must re-inspect first instead of implicitly authorizing network
 * downloads.
 */
export function decideDependencyInstallAction(phase: DependencyPhase | undefined): DependencyInstallDecision {
  if (phase === 'failed' || phase === 'cancelled') return 'refresh-then-retry';
  if (phase === 'needsConsent') return 'download';
  return 'bind';
}

export type DependencyRetryOutcome = 'load' | 'bind' | 'prompt-consent';

export function decidePostRefreshRetryAction(phase: DependencyPhase): DependencyRetryOutcome {
  if (phase === 'ready') return 'load';
  if (phase === 'binding') return 'bind';
  return 'prompt-consent';
}
