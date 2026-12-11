// Keep the desktop stylesheet cascade independent of the JavaScript module graph.
import './style.css';
import './effects.css';
import './pitch-controls.css';
import './save-status.css';
import './audio-routing.css';
import './diagnostics.css';
import './startup.css';
import './preparation-progress.css';
import './directml-settings.css';
import './cpu-settings.css';
import './model-management.css';
import './routing-wizard.css';
import './obs-integration.css';
import { installNativeInteractionGuards, openAuxiliaryWindow, runningInTauri } from './native-window';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { listen } from '@tauri-apps/api/event';
import { type Snapshot, type ThemePreference, isWorkspaceRoute } from './types';
import { preparationActive } from './preparation-progress';
import { routeFromLocation, type ViewRoute } from './router';
import { call, createAppActions } from './app-actions';
import { createWindowActions, readStoredTheme, THEME_EVENT } from './window-actions';
import { createBackendConnection } from './backend-events';
import { createWorkspaceTools } from './workspace-tools';
import { createSessionCommands } from './session-commands';
import { wireHandlers } from './workspace-handlers';
import { renderWorkspace } from './studio-view';
import { AppState } from './app-state';

const root = document.querySelector<HTMLDivElement>('#app');
if (!root) throw new Error('missing #app');
const appRoot = root;
const state = new AppState(routeFromLocation(), readStoredTheme());
const actions = createAppActions(state, render, scheduleRender);
const windowActions = createWindowActions(state, actions, render);
const { routingWizard, modelManagement, obsIntegration } = createWorkspaceTools(state, actions, windowActions, render, scheduleRender);
const commands = createSessionCommands(state, actions, render);
const bindings = { state, actions, commands, windowActions, routingWizard, modelManagement, obsIntegration, render };
const { connect, resyncSnapshot } = createBackendConnection(state, actions, modelManagement, render, scheduleRender, isSplashWindow);

let needsRender = false;

function render(): void {
  if (!isSplashWindow() && document.visibilityState !== 'visible') {
    needsRender = true;
    return;
  }
  needsRender = false;
  renderWorkspace(state, appRoot, routingWizard, modelManagement, obsIntegration,
    () => wireHandlers(bindings), isSplashWindow());
}

installNativeInteractionGuards();
if (runningInTauri()) {
  try {
    state.windowLabel = getCurrentWindow().label;
  } catch {
    // Tauri may still be initializing during a hot reload; syncWindowState retries below.
  }
}

function isSplashWindow(): boolean {
  return state.windowLabel === 'splash' || window.location.hash === '#/splash';
}

function scheduleRender(delay = 70): void {
  if (state.renderTimer !== undefined) return;
  state.renderTimer = window.setTimeout(() => {
    state.renderTimer = undefined;
    render();
  }, delay);
}

window.addEventListener('hashchange', () => {
  state.activeSection = routeFromLocation();
  render();
});
window.addEventListener('popstate', () => {
  state.activeSection = routeFromLocation();
  render();
});

window.addEventListener('keydown', (event) => {
  const target = event.target as HTMLElement | null;
  const editing = target?.matches('input, select, textarea');
  if (event.key === 'Escape' && state.localError) {
    state.localError = null;
    render();
    return;
  }
  if (editing) return;
  if (event.code === 'Space') {
    event.preventDefault();
    const button = document.querySelector<HTMLButtonElement>(state.snapshot?.lifecycle === 'running' ? '#stop' : '#start');
    if (button && !button.disabled) button.click();
  }
  if (event.ctrlKey && event.key.toLowerCase() === 'r') {
    event.preventDefault();
    void resyncSnapshot();
  }
});
windowActions.systemTheme?.addEventListener('change', () => {
  if (state.themePreference === 'system') {
    windowActions.applyTheme();
    render();
  }
});
if (runningInTauri()) {
  void listen<ThemePreference>(THEME_EVENT, (event) => {
    if (event.payload === 'dark' || event.payload === 'light' || event.payload === 'system')
      windowActions.setThemePreference(event.payload, false);
  });
  void listen<string>('vocal-fast://open-route', (event) => {
    if (state.windowLabel !== 'main') return;
    if (event.payload === 'settings' || event.payload === 'diagnostics') {
      void openAuxiliaryWindow(event.payload, (error) => {
        state.localError = error;
        render();
      });
    } else if (isWorkspaceRoute(event.payload)) {
      windowActions.navigateTo(event.payload as ViewRoute);
    }
  });
}
let pollTimer: number | undefined;

async function pollTick(): Promise<void> {
  if (isSplashWindow()) {
    const clock = document.querySelector('.startup-elapsed');
    if (clock) clock.textContent = `${Math.floor((performance.now() - state.splashStartedAt) / 1000)} s`;
    return;
  }
  if (state.activeSection === 'diagnostics' && document.visibilityState === 'visible' && state.snapshot?.audio.active
    && state.diagnosticsHistory.state(true, state.channelConnected, performance.now()) === 'stale') render();
  if (document.visibilityState !== 'visible' || !state.channelConnected || state.busy || state.automaticSaveRequest || state.refreshInFlight) return;
  // Avoid redundant 1 Hz IPC polls when the session is completely idle: the
  // push Channel delivers state transitions, and visibilitychange / Ctrl+R
  // resync on demand. Poll only while audio/session, preparation, restore, or
  // boot activity is in flight.
  const boot = state.snapshot?.boot;
  const bootPending = !!boot && boot.phase !== 'ready' && boot.phase !== 'failed';
  const liveOrPending = !state.snapshot
    || state.snapshot.lifecycle === 'running'
    || state.snapshot.lifecycle === 'loading'
    || state.snapshot.lifecycle === 'stopping'
    || !!state.snapshot.audio.active
    || !!state.snapshot.modelRestorePending
    || preparationActive(state.preparationStatus)
    || bootPending;
  if (!liveOrPending) return;
  // Recover a missed terminal event in an auxiliary window. At most one
  // snapshot is outstanding; the local timer stays independent of its reply.
  if (preparationActive(state.preparationStatus) && performance.now() - state.preparationObservedAt < 5000) return;
  state.refreshInFlight = true;
  try {
    actions.acceptSnapshot(await call<Snapshot>('get_snapshot'));
    render();
  } catch {
    /* Keep the last usable snapshot. */
  } finally {
    state.refreshInFlight = false;
  }
}

function syncPollTimer(): void {
  const shouldRun = isSplashWindow() || document.visibilityState === 'visible';
  if (shouldRun && pollTimer === undefined) {
    pollTimer = window.setInterval(() => { void pollTick(); }, 1000);
  } else if (!shouldRun && pollTimer !== undefined) {
    window.clearInterval(pollTimer);
    pollTimer = undefined;
  }
}

syncPollTimer();
document.addEventListener('visibilitychange', () => {
  const visible = document.visibilityState === 'visible';
  syncPollTimer();
  routingWizard.setVisible(visible && (state.activeSection === 'audio' || state.activeSection === 'settings'));
  if (!isSplashWindow() && visible) {
    if (needsRender) render();
    void resyncSnapshot();
  }
});
windowActions.applyTheme();
render();
void windowActions.syncWindowState();
void connect();
