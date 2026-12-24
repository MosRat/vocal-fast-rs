import assert from 'node:assert/strict';
import test from 'node:test';
import { AppState } from '../src/app-state.ts';
import { decideDependencyInstallAction, decidePostRefreshRetryAction, dependencyGateRequiredForSelection } from '../src/dependency-policy.ts';
import { defaultConfig } from '../src/types.ts';

test('a late snapshot leaves the current revision and local edits intact', () => {
  const state = new AppState('settings', 'light');
  const config = defaultConfig();
  state.acceptSnapshot({ config, configRevision: 4 });
  const draft = { ...config, inputDevice: 'microphone' };
  state.stageDraft(draft);
  assert.equal(state.acceptSnapshot({ config, configRevision: 3 }), false);
  assert.equal(state.draftConfig, draft);
  assert.equal(state.snapshot.configRevision, 4);
  assert.equal(state.draftRevision, 4);
});

test('an autosave acknowledgement preserves edits made during the request', () => {
  const state = new AppState('studio', 'system');
  const config = defaultConfig();
  state.acceptSnapshot({ config, configRevision: 5 });
  const sent = { ...config, outputDevice: 'headphones' };
  state.stageDraft(sent);
  state.automaticSaveRequest = { config: sent, revision: 5 };
  state.stageDraft({ ...sent, outputDevice: 'speakers' });
  assert.equal(state.acceptSnapshot({ config: sent, configRevision: 6 }), true);
  assert.equal(state.draftConfig.outputDevice, 'speakers');
  assert.equal(state.draftBaseConfig, sent);
  assert.equal(state.draftConflict, false);
  assert.equal(state.automaticConfigIsDirty(), true);
});

test('overlapping window edits flag a conflict until the draft is cleared', () => {
  const state = new AppState('studio', 'dark');
  const config = defaultConfig();
  state.acceptSnapshot({ config, configRevision: 1 });
  state.stageDraft({ ...config, inputDevice: 'local' });
  state.acceptSnapshot({ config: { ...config, inputDevice: 'remote' }, configRevision: 2 });
  assert.equal(state.draftConflict, true);
  state.resetDraft();
  assert.equal(state.draftConflict, false);
  assert.equal(state.draftConfig, null);
  assert.equal(state.draftRevision, null);
  assert.equal(state.snapshot.config.inputDevice, 'remote');
});

test('preparation rejects late events without refreshing their timestamp', () => {
  const state = new AppState('studio', 'system');
  const current = { operationId: 2, revision: 3 };
  assert.equal(state.acceptPreparation(current, 10), true);
  assert.equal(state.acceptPreparation({ operationId: 1, revision: 9 }, 20), false);
  assert.equal(state.acceptPreparation({ operationId: 2, revision: 2 }, 30), false);
  assert.equal(state.preparationStatus, current);
  assert.equal(state.preparationObservedAt, 10);
  assert.equal(state.acceptPreparation({ operationId: 3, revision: 0 }, 40), true);
});

test('changing model inspection invalidates previous results and dependency choices', () => {
  const state = new AppState('models', 'system');
  const previous = state.beginModelInspection();
  state.modelInspectionError = 'previous selection failed';
  state.dependencyHubertSource = 'old-hubert';
  state.dependencyRmvpeSource = 'old-rmvpe';
  const next = state.beginModelInspection();
  assert.ok(next.sequence > previous.sequence);
  assert.ok(next.dependencySequence > previous.dependencySequence);
  assert.equal(state.modelInspectionError, null);
  assert.equal(state.dependencyHubertSource, null);
  assert.equal(state.dependencyRmvpeSource, null);
});

test('shared acoustic sources survive voice switching and fresh inspection wins over catalog cache', () => {
  const state = new AppState('studio', 'system');
  state.sharedHubertSource = 'E:/Archive/shared/hubert.vfrm';
  state.sharedRmvpeSource = 'E:/Archive/shared/rmvpe.vfrm';
  state.selectedModelPath = 'E:/Archive/voices/a.vfrm';
  state.modelCatalog = {
    root: 'E:/Archive',
    entries: [{ path: 'E:/Archive/voices/a.vfrm', components: { synth: { present: true }, hubert: { present: false }, rmvpe: { present: false }, retrieval: { present: false }, automaticTensorRt: false } }],
    issues: [],
  };
  state.modelInspection = {
    path: 'E:/Archive/voices/a.vfrm',
    selectionPath: 'E:/Archive/voices/a.vfrm',
    components: { synth: { present: true }, hubert: { present: true }, rmvpe: { present: true }, retrieval: { present: true }, automaticTensorRt: true },
  };
  assert.equal(state.selectedComponents().automaticTensorRt, true);
  assert.equal(state.effectiveHubertSource(), 'E:/Archive/shared/hubert.vfrm');
  assert.equal(state.effectiveRmvpeSource(), 'E:/Archive/shared/rmvpe.vfrm');
  state.beginModelInspection();
  assert.equal(state.effectiveHubertSource(), 'E:/Archive/shared/hubert.vfrm');
  assert.equal(state.effectiveRmvpeSource(), 'E:/Archive/shared/rmvpe.vfrm');
});

test('acceptDependencyStatus rejects stale passive broadcasts for other models and enforces retrieval lock', () => {
  const state = new AppState('studio', 'system');
  state.selectedModelPath = 'E:/Archive/voices/b.vfrm';
  assert.equal(state.acceptDependencyStatus({ jobId: 0, revision: 0, phase: 'needsConsent', modelPath: 'E:/Archive/voices/a.vfrm' }, 10), false);
  assert.equal(state.acceptDependencyStatus({ jobId: 0, revision: 0, phase: 'binding', modelPath: 'E:/Archive/voices/b.vfrm' }, 20), true);
  assert.equal(state.acceptDependencyStatus({ jobId: 2, revision: 1, phase: 'downloading', modelPath: 'E:/Archive/voices/b.vfrm' }, 30), true);
  assert.equal(state.acceptDependencyStatus({ jobId: 0, revision: 0, phase: 'needsConsent', modelPath: 'E:/Archive/voices/b.vfrm' }, 40), false);
  assert.equal(state.acceptDependencyStatus({ jobId: 2, revision: 0, phase: 'queued', modelPath: 'E:/Archive/voices/b.vfrm' }, 50), false);
  state.acceptSnapshot({ config: defaultConfig(), configRevision: 1, engine: { state: 'ready', lastError: null, supportsRetrieval: false } });
  assert.equal(state.supportsRetrieval(), false);
});

test('acceptDependencyStatus accepts resolved VFRM path for a pasted model directory', () => {
  const state = new AppState('studio', 'system');
  state.selectedModelPath = 'E:/Archive/voices/single-folder';
  state.modelInspection = {
    path: 'E:/Archive/voices/single-folder/voice.vfrm',
    selectionPath: 'E:/Archive/voices/single-folder',
    components: { synth: { present: true }, hubert: { present: false }, rmvpe: { present: false }, retrieval: { present: false }, automaticTensorRt: false },
  };
  assert.equal(
    state.acceptDependencyStatus({ jobId: 0, revision: 0, phase: 'binding', modelPath: 'E:/Archive/voices/single-folder/voice.vfrm' }, 10),
    true,
  );
  assert.equal(state.modelDependencyStatus?.phase, 'binding');
});

test('dependency gate blocks inherited TensorRT artifacts on voice switch while allowing autosaved custom overrides', () => {
  const cfg = defaultConfig();
  cfg.backend = 'tensorRtRtx';
  cfg.tensorrt.artifactsPath = 'C:/cache/voice-a/pipeline.json';
  // Same voice keeps cached artifacts bypass.
  assert.equal(
    dependencyGateRequiredForSelection('E:/voices/a.vfrm', 'E:/voices/a.vfrm', cfg, false, 'tensorRtRtx'),
    false,
  );
  // Switching from loaded voice A to voice B blocks inherited voice A artifacts.
  assert.equal(
    dependencyGateRequiredForSelection('E:/voices/b.vfrm', 'E:/voices/a.vfrm', cfg, false, 'tensorRtRtx'),
    true,
  );
  // Explicit custom TensorRT override entered for voice B survives autosave even while voice A is loaded.
  assert.equal(
    dependencyGateRequiredForSelection('E:/voices/b.vfrm', 'E:/voices/a.vfrm', cfg, true, 'tensorRtRtx'),
    false,
  );
  // After unload (unload clears artifactsPath on backend), a voice with no artifacts requires the gate.
  const unloadedCfg = defaultConfig();
  unloadedCfg.backend = 'tensorRtRtx';
  assert.equal(
    dependencyGateRequiredForSelection('E:/voices/b.vfrm', null, unloadedCfg, false, 'tensorRtRtx'),
    true,
  );
  // With no loaded model, an autosaved custom artifactsPath is honored even after autosave matches snapshot.
  assert.equal(
    dependencyGateRequiredForSelection('E:/voices/b.vfrm', null, cfg, false, 'tensorRtRtx'),
    false,
  );
  // DirectML custom external ONNX and Passthrough bypass VFRM bundle gate.
  cfg.directmlSourcesPath = 'E:/custom-dml';
  assert.equal(dependencyGateRequiredForSelection('E:/voices/b.vfrm', null, cfg, false, 'directMl'), false);
  assert.equal(dependencyGateRequiredForSelection('E:/voices/b.vfrm', null, cfg, false, 'passthrough'), false);
});

test('retrying failed or cancelled dependency prep never authorizes download without consent', () => {
  assert.equal(decideDependencyInstallAction('needsConsent'), 'download');
  assert.equal(decideDependencyInstallAction('binding'), 'bind');
  assert.equal(decideDependencyInstallAction('failed'), 'refresh-then-retry');
  assert.equal(decideDependencyInstallAction('cancelled'), 'refresh-then-retry');
  assert.equal(decidePostRefreshRetryAction('ready'), 'load');
  assert.equal(decidePostRefreshRetryAction('binding'), 'bind');
  assert.equal(decidePostRefreshRetryAction('needsConsent'), 'prompt-consent');
});
