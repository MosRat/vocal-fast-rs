import { WebviewWindow } from '@tauri-apps/api/webviewWindow';
import type { ErrorReport } from './types';
import { normalizeError } from './error-report';

export function runningInTauri(): boolean {
  return '__TAURI_INTERNALS__' in window;
}

function isNativeInspectorShortcut(event: KeyboardEvent): boolean {
  const modifier = event.ctrlKey || event.metaKey;
  const key = event.key.toLowerCase();
  return (
    event.key === 'F12' ||
    event.key === 'ContextMenu' ||
    (event.shiftKey && event.key === 'F10') ||
    (modifier && event.shiftKey && (key === 'i' || key === 'j' || key === 'c')) ||
    (modifier && key === 'u')
  );
}

/** Keep Tauri windows feeling like a native shell while leaving Vite preview usable. */
export function installNativeInteractionGuards(): void {
  if (!runningInTauri()) return;
  document.addEventListener(
    'contextmenu',
    (event) => {
      event.preventDefault();
      event.stopPropagation();
    },
    { capture: true },
  );
  document.addEventListener(
    'auxclick',
    (event) => {
      if (event.button === 2) {
        event.preventDefault();
        event.stopPropagation();
      }
    },
    { capture: true },
  );
  window.addEventListener(
    'keydown',
    (event) => {
      if (!isNativeInspectorShortcut(event)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
    },
    { capture: true },
  );
}

type AuxiliaryWindow = 'settings' | 'diagnostics';

export async function openAuxiliaryWindow(kind: AuxiliaryWindow, report: (error: ErrorReport) => void): Promise<void> {
  const label = `vocal-${kind}`;
  if (!runningInTauri()) {
    window.open(`/#/${kind}`, `${label}-preview`, 'noopener,noreferrer');
    return;
  }
  try {
    const existing = await WebviewWindow.getByLabel(label);
    if (existing) {
      await existing.show();
      await existing.setFocus();
      return;
    }
    const child = new WebviewWindow(label, {
      url: `/#/${kind}`,
      title: kind === 'settings' ? 'vocal-fast · Settings' : 'vocal-fast · Diagnostics',
      width: kind === 'settings' ? 760 : 980,
      height: kind === 'settings' ? 680 : 720,
      minWidth: kind === 'settings' ? 560 : 760,
      minHeight: 520,
      resizable: true,
      decorations: false,
      shadow: true,
      visible: false,
      zoomHotkeysEnabled: false,
      noRedirectionBitmap: true,
      parent: 'main',
      focus: true,
      center: true,
    });
    let settled = false;
    let unlistenError: (() => void) | null = null;
    let unlistenCreated: (() => void) | null = null;
    unlistenCreated = await child.once('tauri://created', async () => {
      settled = true;
      unlistenError?.();
      await child.show();
      await child.setFocus();
    });
    const registeredError = await child.once('tauri://error', (event) => {
      settled = true;
      unlistenCreated?.();
      report({
        code: 'window_error',
        message: String(event.payload ?? 'Unable to open window'),
        recoverable: true,
      });
    });
    if (settled) {
      registeredError();
    } else {
      unlistenError = registeredError;
    }
  } catch (error) {
    report(normalizeError(error));
  }
}
