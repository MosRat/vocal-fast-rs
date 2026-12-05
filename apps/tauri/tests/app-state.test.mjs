import assert from 'node:assert/strict';
import test from 'node:test';
import { AppState } from '../src/app-state.ts';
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
