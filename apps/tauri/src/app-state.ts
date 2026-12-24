import { samePath } from './format.ts';
import { defaultConfig, type AudioDeviceCatalog, type BootStatus, type ErrorReport, type GuiConfig, type ModelCatalog, type ModelArtifactInspection, type ModelComponents, type ModelDependencyStatus, type ProcessingBackendCatalog, type Snapshot, type StartupResources, type PreparationStatus, type ThemePreference } from './types.ts';
import { DiagnosticsHistory } from './diagnostics-history.ts';
import { automaticConfig, applyRetrievalClamp, rebaseConfigDraft, sameConfig } from './config-draft.ts';
import type { ViewRoute } from './router';

export class AppState {
  snapshot: Snapshot | null = null;
  readonly diagnosticsHistory = new DiagnosticsHistory();
  devices: AudioDeviceCatalog | null = null;
  modelCatalog: ModelCatalog | null = null;
  processingBackends: ProcessingBackendCatalog | null = null;
  channelConnected = false;

  readonly lastActionAt = new Map<string, number>();
  busy = false;
  activeAction: string | null = null;
  actionStartedAt = 0;
  actionPreparationId = 0;
  preparationStatus: PreparationStatus | null = null;
  bootStatus: BootStatus | null = null;
  startupResources: StartupResources | null = null;
  preparationObservedAt = performance.now();
  localError: ErrorReport | null = null;
  refreshInFlight = false;
  lastEventSequence = 0;
  resyncInFlight = false;

  themePreference: ThemePreference;
  activeSection: ViewRoute;
  windowMaximized = false;
  windowLabel = 'main';
  errorDialogOpen = false;
  renderTimer: number | undefined;
  readonly splashStartedAt = performance.now();

  draftConfig: GuiConfig | null = null;
  draftRevision: number | null = null;
  draftBaseConfig: GuiConfig | null = null;
  draftConflict = false;
  automaticSaveTimer: number | undefined;
  automaticSaveState: 'idle' | 'pending' | 'saving' | 'saved' | 'failed' = 'idle';
  automaticSaveError: ErrorReport | null = null;
  automaticSaveRequest: { config: GuiConfig; revision: number } | null = null;
  savedFeedbackUntil = 0;
  savedFeedbackTimer: number | undefined;
  automaticConflictRetries = 0;

  selectedModelPath: string | undefined;
  modelInspection: (ModelArtifactInspection & { selectionPath: string }) | null = null;
  modelInspectionError: string | null = null;
  modelDependencyStatus: ModelDependencyStatus | null = null;
  lastDependencyEventAt = 0;
  dependencyHubertSource: string | null = null;
  dependencyRmvpeSource: string | null = null;
  sharedHubertSource: string | null = null;
  sharedRmvpeSource: string | null = null;
  customTensorRtArtifactsForPath: string | null = null;
  dependencyInspectionSequence = 0;
  inspectionSequence = 0;
  inspectionTimer: number | undefined;

  constructor(route: ViewRoute, theme: ThemePreference) {
    this.activeSection = route;
    this.themePreference = theme;
  }

  configIsDirty(): boolean {
    if (!this.draftConfig) return false;
    return JSON.stringify(this.draftConfig) !== JSON.stringify(this.snapshot?.config ?? defaultConfig());
  }

  profileIsDirty(): boolean {
    return !!this.draftConfig && this.draftConfig.tensorrt.profile !== this.snapshot?.config.tensorrt.profile;
  }

  automaticConfigIsDirty(): boolean {
    return !!this.draftConfig && !!this.snapshot && !sameConfig(automaticConfig(this.draftConfig, this.snapshot.config), this.snapshot.config);
  }

  modelSelectionPath(): string {
    return this.selectedModelPath ?? this.snapshot?.config.modelPath ?? '';
  }

  effectiveHubertSource(): string | null {
    return this.dependencyHubertSource ?? this.sharedHubertSource;
  }

  effectiveRmvpeSource(): string | null {
    return this.dependencyRmvpeSource ?? this.sharedRmvpeSource;
  }

  selectedComponents(): ModelComponents | null {
    const path = this.modelSelectionPath();
    const inspected = this.modelInspection
      && (samePath(this.modelInspection.path, path) || samePath(this.modelInspection.selectionPath, path))
      ? this.modelInspection.components
      : null;
    return inspected ?? this.modelCatalog?.entries.find(entry => samePath(entry.path, path))?.components ?? null;
  }

  supportsRetrieval(): boolean {
    if (this.snapshot?.engine?.supportsRetrieval === false) return false;
    if (this.snapshot?.config.backend === 'directMl' && this.snapshot.config.directmlSourcesPath
      && this.snapshot.engine?.supportsRetrieval === true) return true;
    const loadedPath = this.snapshot?.config.modelPath;
    if (loadedPath) {
      const components = samePath(this.modelSelectionPath(), loadedPath)
        ? this.selectedComponents()
        : this.modelCatalog?.entries.find(entry => samePath(entry.path, loadedPath))?.components ?? null;
      if (components && !components.retrieval.present) return false;
    } else {
      const components = this.selectedComponents();
      if (components?.synth.present && !components.retrieval.present) return false;
    }
    return true;
  }

  acceptDependencyStatus(next: ModelDependencyStatus, observedAt: number): boolean {
    const current = this.modelDependencyStatus;
    const activeJob = !!current && current.jobId > 0
      && ['queued', 'listing', 'downloading', 'binding', 'cancelling'].includes(current.phase);
    if (current && current.jobId > 0 && current.jobId === next.jobId
      && (current.phase === 'cancelling' || current.phase === 'cancelled') && next.phase === 'ready') return false;
    if (activeJob && next.jobId === 0) return false;
    if (next.modelPath) {
      const selected = this.modelSelectionPath().trim();
      const resolvedSelected = this.modelInspection && samePath(this.modelInspection.selectionPath, selected)
        ? this.modelInspection.path
        : null;
      const matchesSelection = !selected
        || samePath(selected, next.modelPath)
        || (!!resolvedSelected && samePath(resolvedSelected, next.modelPath));
      if (!matchesSelection) return false;
    }
    if (current && next.jobId > 0 && current.jobId > 0
      && (next.jobId < current.jobId || (next.jobId === current.jobId && next.revision < current.revision))) {
      return false;
    }
    this.modelDependencyStatus = next;
    this.lastDependencyEventAt = observedAt;
    return true;
  }

  profileBuildRequired(): boolean {
    return this.snapshot?.config.backend === 'tensorRtRtx' && this.snapshot.lastConfigUpdate === 'planBuildRequired';
  }

  stageDraft(next: GuiConfig): void {
    const base = this.snapshot?.config ?? defaultConfig();
    if (this.draftConfig === null) {
      this.draftRevision = this.snapshot?.configRevision ?? 0;
      this.draftBaseConfig = base;
    }
    this.draftConfig = next;
  }

  resetDraft(): void {
    this.draftConfig = null;
    this.draftRevision = null;
    this.draftBaseConfig = null;
    this.draftConflict = false;
    this.automaticSaveError = null;
  }

  beginModelInspection() {
    const sequence = ++this.inspectionSequence;
    const dependencySequence = ++this.dependencyInspectionSequence;
    this.modelInspection = null;
    this.modelInspectionError = null;
    this.modelDependencyStatus = null;
    this.dependencyHubertSource = null;
    this.dependencyRmvpeSource = null;
    this.customTensorRtArtifactsForPath = null;
    return { sequence, dependencySequence };
  }

  acceptSnapshot(next: Snapshot): boolean {
    // A late command reply must not roll back a newer configuration from another window.
    if (this.snapshot && next.configRevision < this.snapshot.configRevision) return false;
    if (this.draftConfig && this.draftBaseConfig) {
      const request = this.automaticSaveRequest;
      const acknowledged = request && next.configRevision > request.revision
        && sameConfig(next.config, request.config);
      const rebased = rebaseConfigDraft(applyRetrievalClamp(this.draftConfig, next), acknowledged ? request.config : this.draftBaseConfig, next.config);
      this.draftConfig = rebased.config;
      this.draftConflict ||= rebased.conflicts.length > 0;
      this.draftRevision = next.configRevision;
      this.draftBaseConfig = next.config;
    }
    this.snapshot = next;
    this.diagnosticsHistory.observe(next.audio, performance.now());
    return true;
  }

  acceptPreparation(status: PreparationStatus | undefined, observedAt: number): boolean {
    if (!status || (this.preparationStatus && (status.operationId < this.preparationStatus.operationId
      || status.operationId === this.preparationStatus.operationId && status.revision < this.preparationStatus.revision))) return false;
    this.preparationStatus = status;
    this.preparationObservedAt = observedAt;
    return true;
  }
}
