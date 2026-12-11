import { runningInTauri } from './native-window';
import { setTheme as setNativeTheme } from '@tauri-apps/api/app';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { emit } from '@tauri-apps/api/event';
import type { Snapshot, ThemePreference } from './types';
import { normalizeError } from './error-report';
import { navigate as commitRoute, type ViewRoute } from './router';
import { call, type AppActions } from './app-actions';
import type { AppState } from './app-state';

export const THEME_EVENT = 'vocal-fast://theme-changed';
const THEME_STORAGE_KEY = 'vocal-fast.theme';
export function readStoredTheme(): ThemePreference {
  try {
    const value = localStorage.getItem(THEME_STORAGE_KEY);
    return value === 'dark' || value === 'light' || value === 'system' ? value : 'system';
  } catch {
    return 'system';
  }
}

export function createWindowActions(state: AppState, actions: AppActions, render: () => void) {
  const systemTheme = window.matchMedia?.('(prefers-color-scheme: dark)');

  function setThemePreference(next: ThemePreference, broadcast = true): void {
    state.themePreference = next;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // The native theme still applies when browser storage is unavailable.
    }
    applyTheme();
    void setNativeTheme(next === 'system' ? null : next).catch(() => undefined);
    if (broadcast && runningInTauri()) void emit<ThemePreference>(THEME_EVENT, next).catch(() => undefined);
    render();
  }

  function navigateTo(route: ViewRoute): void {
    state.activeSection = route;
    commitRoute(route, render);
  }

  async function windowCommand(command: 'minimize' | 'maximize' | 'close'): Promise<void> {
    try {
      const current = getCurrentWindow();
      if (command === 'minimize') await current.minimize();
      else if (command === 'maximize') {
        await current.toggleMaximize();
        await syncWindowState();
      } else if (current.label === 'main') {
        if (state.snapshot?.lifecycle === 'running') {
          await actions.runAction(() => call<Snapshot>('stop_session'), 'close-stop');
        }
        await current.hide();
      } else {
        // Close auxiliary windows (Settings / Diagnostics) instead of hiding
        // them so their WebView2 processes are freed and closing Diagnostics
        // never interrupts an active voice conversion session.
        await current.close();
      }
    } catch (error) {
      state.localError = normalizeError(error);
      render();
    }
  }

  async function syncWindowState(): Promise<void> {
    try {
      const current = getCurrentWindow();
      state.windowLabel = current.label;
      state.windowMaximized = await current.isMaximized();
      render();
    } catch {
      /* Browser preview has no native window. */
    }
  }

  function applyTheme(): void {
    const dark = state.themePreference === 'dark' || (state.themePreference === 'system' && (systemTheme?.matches ?? true));
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
  }

  return { setThemePreference, navigateTo, windowCommand, syncWindowState, applyTheme, systemTheme };
}

export type WindowActions = ReturnType<typeof createWindowActions>;
