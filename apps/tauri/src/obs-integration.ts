import { displayPath, escapeHtml } from './format';
import { icon } from './icons';
import { on } from './view';

export interface ObsInstallation {
  id: string;
  label: string;
  kind: 'standardProgramData' | 'portableDirectory' | 'customDirectory';
  obsRoot: string | null;
  portable: boolean;
  pluginDllPath: string;
  pluginDataDir: string;
  pluginRootDir: string;
}

export interface ObsPluginStatus {
  installed: boolean;
  needsUpgrade: boolean;
  obsRunning: boolean;
  availableVersion: string;
  installedVersion: string | null;
  activeTarget: ObsInstallation;
  runtimeDir: string | null;
  runtimeCorePresent: boolean;
  pluginBundlePresent: boolean;
  installations: ObsInstallation[];
  issues: string[];
}

export interface ObsInstallOutcome {
  installedDll: string;
  installedDataDir: string;
  manifestPath: string;
  runtimeDir: string;
  portable: boolean;
  obsRestartRequired: boolean;
  elevated: boolean;
  pluginVersion: string;
}

export interface ObsUninstallOutcome {
  removedFiles: number;
  targetDll: string;
  obsRestartRequired: boolean;
}

interface ObsIntegrationDeps {
  invoke: <T>(command: string, args?: Record<string, unknown>) => Promise<T>;
  native: () => boolean;
  changed: () => void;
}

export class ObsIntegration {
  private readonly deps: ObsIntegrationDeps;
  private status: ObsPluginStatus | null = null;
  private selectedTargetDir: string | null = null;
  private busy = false;
  private feedback: string | null = null;
  private error: string | null = null;
  private loaded = false;
  private refreshSeq = 0;

  constructor(deps: ObsIntegrationDeps) {
    this.deps = deps;
  }

  ensureLoaded(): void {
    if (this.loaded || !this.deps.native()) return;
    this.loaded = true;
    void this.refresh();
  }

  async refresh(): Promise<void> {
    if (!this.deps.native()) return;
    const seq = ++this.refreshSeq;
    const targetDir = this.selectedTargetDir;
    this.busy = true;
    this.error = null;
    this.deps.changed();
    try {
      const next = await this.deps.invoke<ObsPluginStatus>('obs_plugin_status', {
        targetDir,
      });
      if (seq !== this.refreshSeq) return;
      this.status = next;
    } catch (err) {
      if (seq !== this.refreshSeq) return;
      this.error = err instanceof Error ? err.message : String(err);
    } finally {
      if (seq === this.refreshSeq) {
        this.busy = false;
        this.deps.changed();
      }
    }
  }

  private async install(): Promise<void> {
    if (!this.deps.native() || this.busy) return;
    this.busy = true;
    this.error = null;
    this.feedback = null;
    this.deps.changed();
    try {
      const outcome = await this.deps.invoke<ObsInstallOutcome>('obs_plugin_install', {
        targetDir: this.selectedTargetDir,
      });
      this.feedback = outcome.obsRestartRequired
        ? `Installed v${outcome.pluginVersion}. Restart OBS Studio to load Vocal Fast Voice Changer.`
        : `Installed v${outcome.pluginVersion}. In OBS Studio: Mic/Aux -> Filters -> + -> Vocal Fast Voice Changer.`;
      this.status = await this.deps.invoke<ObsPluginStatus>('obs_plugin_status', {
        targetDir: this.selectedTargetDir,
      });
    } catch (err) {
      this.error = err instanceof Error ? err.message : String(err);
    } finally {
      this.busy = false;
      this.deps.changed();
    }
  }

  private async uninstall(): Promise<void> {
    if (!this.deps.native() || this.busy) return;
    this.busy = true;
    this.error = null;
    this.feedback = null;
    this.deps.changed();
    try {
      const outcome = await this.deps.invoke<ObsUninstallOutcome>('obs_plugin_uninstall', {
        targetDir: this.selectedTargetDir,
      });
      this.feedback = outcome.obsRestartRequired
        ? 'Removed OBS plugin files. Restart OBS Studio to finish unloading.'
        : `Removed ${outcome.removedFiles} OBS plugin file(s).`;
      this.status = await this.deps.invoke<ObsPluginStatus>('obs_plugin_status', {
        targetDir: this.selectedTargetDir,
      });
    } catch (err) {
      this.error = err instanceof Error ? err.message : String(err);
    } finally {
      this.busy = false;
      this.deps.changed();
    }
  }

  private async pickCustomDirectory(): Promise<void> {
    if (!this.deps.native() || this.busy) return;
    this.busy = true;
    this.deps.changed();
    let picked: string | null = null;
    try {
      picked = await this.deps.invoke<string | null>('obs_pick_directory');
    } catch (err) {
      this.error = err instanceof Error ? err.message : String(err);
    } finally {
      this.busy = false;
      this.deps.changed();
    }
    if (picked) {
      this.selectedTargetDir = picked;
      await this.refresh();
    }
  }

  render(scope: string): string {
    const status = this.status;
    const badge = !status
      ? '<span class="obs-badge">Checking…</span>'
      : status.installed && !status.needsUpgrade
        ? `<span class="obs-badge ready">${icon('check', 13)} Installed v${escapeHtml(status.installedVersion ?? status.availableVersion)}</span>`
        : status.installed && status.needsUpgrade
          ? `<span class="obs-badge warn">Update / Repair available</span>`
          : '<span class="obs-badge">Not installed</span>';

    const targetOptions = status
      ? status.installations
          .map((item) => {
            const value = item.obsRoot ?? 'programdata';
            const selected =
              (this.selectedTargetDir === null && item.id === status.activeTarget.id) ||
              this.selectedTargetDir === value;
            return `<option value="${escapeHtml(value)}" ${selected ? 'selected' : ''}>${escapeHtml(item.label)}</option>`;
          })
          .join('')
      : '<option value="">Auto-detect OBS Studio</option>';

    const customOption =
      this.selectedTargetDir &&
      status &&
      !status.installations.some((item) => (item.obsRoot ?? 'programdata') === this.selectedTargetDir)
        ? `<option value="${escapeHtml(this.selectedTargetDir)}" selected>Custom · ${escapeHtml(displayPath(this.selectedTargetDir))}</option>`
        : '';

    const primaryLabel = status?.installed
      ? status.needsUpgrade
        ? 'Update OBS Plugin'
        : 'Reinstall / Repair'
      : 'Install to OBS Studio';

    const notices: string[] = [];
    if (status?.obsRunning) {
      notices.push('OBS Studio is currently running. Close OBS before upgrading, or restart OBS after installing.');
    }
    if (status) {
      for (const issue of status.issues) notices.push(issue);
    }

    return `<section class="obs-integration" data-obs-scope="${escapeHtml(scope)}">
      <div class="obs-integration-header">
        <div>
          <div class="kicker">OBS STUDIO DIRECT PLUGIN</div>
          <h4>Zero-Driver OBS Audio Filter</h4>
          <p>Run Vocal Fast directly inside OBS Studio on any microphone source — no Voicemeeter or virtual audio cable required.</p>
        </div>
        ${badge}
      </div>
      <div class="obs-target-row">
        <label class="field-label">
          <span>OBS Installation Target</span>
          <select data-obs-target="${escapeHtml(scope)}" ${this.busy || !this.deps.native() ? 'disabled' : ''}>
            ${targetOptions}${customOption}
          </select>
        </label>
        <button type="button" class="button secondary" data-obs-action="pick" ${this.busy || !this.deps.native() ? 'disabled' : ''}>${icon('folder', 15)}<span>Custom Folder</span></button>
      </div>
      ${status ? `<div class="obs-paths"><span><strong>Plugin DLL:</strong> <code>${escapeHtml(displayPath(status.activeTarget.pluginDllPath))}</code></span><span><strong>Shared Core:</strong> <code>${escapeHtml(status.runtimeDir ? displayPath(status.runtimeDir) : 'Not found')}</code></span></div>` : ''}
      ${notices.length ? `<div class="obs-notice">${notices.map((n) => `<p>${escapeHtml(n)}</p>`).join('')}</div>` : ''}
      ${this.feedback ? `<div class="obs-feedback">${icon('check', 14)}<span>${escapeHtml(this.feedback)}</span></div>` : ''}
      ${this.error ? `<div class="obs-error" role="alert">${icon('alert', 14)}<span>${escapeHtml(this.error)}</span></div>` : ''}
      <div class="obs-actions">
        <button type="button" class="button primary" data-obs-action="install" ${this.busy || !this.deps.native() || (status !== null && !status.pluginBundlePresent) ? 'disabled' : ''}>${icon('sparkle', 15)}<span>${this.busy ? 'Working…' : primaryLabel}</span></button>
        ${status?.installed ? `<button type="button" class="button ghost" data-obs-action="uninstall" ${this.busy ? 'disabled' : ''}>Uninstall</button>` : ''}
        <button type="button" class="button ghost" data-obs-action="refresh" ${this.busy || !this.deps.native() ? 'disabled' : ''}>${icon('refresh', 14)}<span>Refresh</span></button>
      </div>
      <p class="obs-guide">After installing: in OBS Studio, right-click your Microphone source → <strong>Filters</strong> → <strong>+</strong> → <strong>Vocal Fast Voice Changer</strong>.</p>
    </section>`;
  }

  wire(): void {
    document.querySelectorAll<HTMLSelectElement>('[data-obs-target]').forEach((select) => {
      on(select, 'change', () => {
        this.selectedTargetDir = select.value || null;
        void this.refresh();
      });
    });
    document.querySelectorAll<HTMLButtonElement>('[data-obs-action]').forEach((btn) => {
      on(btn, 'click', () => {
        const action = btn.dataset.obsAction;
        if (action === 'install') void this.install();
        else if (action === 'uninstall') void this.uninstall();
        else if (action === 'refresh') void this.refresh();
        else if (action === 'pick') void this.pickCustomDirectory();
      });
    });
  }
}
