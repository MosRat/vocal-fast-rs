import { escapeHtml as e } from './format';
import { icon } from './icons';
import { on } from './view';
import { normalizeError } from './error-report';
import { endpointRole, levelDb, routingDeviceIssue, type RoutingApplied, type RoutingPlan, type RoutingView } from './routing-types';
import type { AudioDeviceCatalog, GuiConfig } from './types';
import './routing-wizard.css';

interface Dependencies {
  invoke<T>(command: string, args?: Record<string, unknown>): Promise<T>;
  perform<T>(work: () => Promise<T>): Promise<T>;
  native(): boolean;
  changed(): void;
  config(): GuiConfig;
  revision(): number;
  completed(result: RoutingApplied): void;
  devices(catalog: AudioDeviceCatalog): void;
  studio(): void;
}

/** Wizard drafts never enter session autosave. One explicit transaction saves
 * endpoint IDs and applies the reviewed mixer parameters on the Rust side. */
export class RoutingWizard {
  private opened = false;
  private step = 0;
  private view: RoutingView | null = null;
  private plan: RoutingPlan | null = null;
  private pending = false;
  private error: string | null = null;
  private notice: string | null = null;
  private captureId = '';
  private renderId = '';
  private b2Id = '';
  private monitor = false;
  constructor(private deps: Dependencies) {}

  private async task(work: () => Promise<void>): Promise<void> {
    if (this.pending) return;
    this.pending = true; this.error = null; this.notice = null; this.deps.changed();
    try { await work(); }
    catch (error) {
      this.error = normalizeError(error).message;
      this.plan = null;
      // A failed apply can leave a recovery journal, or succeed before a device
      // refresh fails. Always discover that record before offering another apply.
      if (this.deps.native()) {
        try { await this.detect(); } catch { /* Preserve the original failure. */ }
      }
    }
    finally { this.pending = false; this.deps.changed(); }
  }

  private observe(view: RoutingView): void {
    this.view = view;
    this.deps.devices(view.devices);
    const devices = view.devices.devices;
    if (view.status.selection) {
      this.captureId = view.status.selection.after.captureId ?? '';
      this.renderId = view.status.selection.after.renderId ?? '';
      this.monitor = view.status.monitor;
    }
    const candidates = (role: ReturnType<typeof endpointRole>) => devices.filter(d => endpointRole(d) === role);
    const microphones = candidates('physical').filter(d => d.input);
    if (!view.status.selection && !microphones.some(d => d.id === this.captureId)) {
      this.captureId = microphones.find(d => d.id === this.deps.config().inputDevice)?.id ?? microphones.find(d => d.defaultInput)?.id ?? (microphones.length === 1 ? microphones[0].id : '');
    }
    for (const [role, key] of [['auxPlayback', 'renderId'], ['b2Recording', 'b2Id']] as const) {
      if (key === 'renderId' && view.status.selection) continue;
      const choices = candidates(role);
      if (!choices.some(d => d.id === this[key])) this[key] = choices.length === 1 ? choices[0].id : '';
    }
  }

  private async detect(): Promise<void> {
    this.plan = null;
    this.observe(await this.deps.invoke<RoutingView>('routing_status'));
    if (this.view?.status.backupPath) this.step = 3;
    else if (this.step === 3) this.step = 0;
  }

  render(prefix: string, locked: boolean): string {
    const native = this.deps.native();
    const status = this.view?.status;
    const disable = locked || this.pending || !native;
    const action = (key: string, label: string, disabled = false, primary = false) => `<button type="button" class="button ${primary ? 'primary' : 'secondary'}" data-routing-action="${key}" ${disabled ? 'disabled' : ''}>${e(label)}</button>`;
    const deviceLabel = (id: string) => this.view?.devices.devices.find(d => d.id === id)?.name ?? id;
    const select = (key: 'captureId' | 'renderId' | 'b2Id', label: string, role: ReturnType<typeof endpointRole>) => {
      const choices = (this.view?.devices.devices ?? []).filter(d => endpointRole(d) === role && (key === 'captureId' ? d.input : true));
      return `<label class="field-label"><span>${e(label)}</span><select data-routing-field="${key}" ${disable || !!status?.backupPath ? 'disabled' : ''}><option value="">Choose a device</option>${choices.map(d => `<option value="${e(d.id)}" ${d.id === this[key] ? 'selected' : ''}>${e(d.name)}</option>`).join('')}</select></label>`;
    };
    const issue = routingDeviceIssue(this.view?.devices.devices ?? [], this.captureId, this.renderId, this.b2Id);
    const route = `<div class="routing-flow" aria-label="Audio connection"><span>Physical microphone</span><b aria-hidden="true">→</b><span>vocal-fast</span><b aria-hidden="true">→</b><span>Voicemeeter AUX</span><b aria-hidden="true">→</b><span>B2 virtual microphone</span></div>`;
    let body = '';
    if (this.opened) {
      if (this.step === 0) {
        body = `<section class="routing-step"><h4>1. Install and detect Banana</h4><p>Banana provides the virtual microphone. Install from the official website with administrator rights, reboot Windows, then detect again.</p><div class="routing-actions">${action('download', 'Official download', !native)}${action('manual', 'User guide', !native)}${action('detect', this.pending ? 'Detecting…' : 'Detect devices', this.pending || !native)}${action('start', status?.running ? 'Open Banana' : 'Start Banana', disable || !status?.installed || !!status?.edition && status.edition !== 2)}</div>${status ? `<div class="routing-status" role="status"><strong>${status.running ? `Voicemeeter ${e(status.version ?? '')}` : status.installed ? 'Installed' : 'Not detected'}</strong><span>${e(status.message)}</span></div>` : ''}<p>Select your headphones or speakers under <strong>Hardware Out → A1</strong> in Banana. A1 clocks its audio engine, including the virtual output. Use headphones if you enable monitoring.</p>${status?.a1Device ? `<p class="routing-success">A1: ${e(status.a1Device)}</p>` : ''}<div class="routing-actions">${action('next', 'Choose connection', disable || !status?.running || status.edition !== 2 || !status.a1Device, true)}</div></section>`;
      } else if (this.step === 1) {
        body = `<section class="routing-step"><h4>2. Choose the connection</h4><div class="routing-fields">${select('captureId', 'Your physical microphone', 'physical')}${select('renderId', 'vocal-fast output → AUX playback', 'auxPlayback')}${select('b2Id', 'Chat / game microphone ← B2 recording', 'b2Recording')}</div><label class="routing-check"><input type="checkbox" data-routing-field="monitor" ${this.monitor ? 'checked' : ''} ${disable ? 'disabled' : ''}/>Listen to the converted voice through A1 headphones</label><p>Device labels “Input” and “Output” describe Voicemeeter's side. This wizard connects the correct Windows playback and recording endpoints.</p>${issue ? `<p class="routing-hint">${e(issue)}</p>` : ''}<div class="routing-actions">${action('back', 'Back', this.pending)}${action('preview', 'Review connection', disable || !!issue, true)}</div></section>`;
      } else if (this.step === 2) {
        const changed = this.plan?.changes.filter(c => c.before !== c.after) ?? [];
        body = `<section class="routing-step"><h4>3. Review and apply</h4>${route}<dl class="routing-details"><dt>Capture</dt><dd>${e(deviceLabel(this.captureId))}</dd><dt>Render</dt><dd>${e(deviceLabel(this.renderId))}</dd><dt>Target app microphone</dt><dd>${e(deviceLabel(this.b2Id))}</dd><dt>Listen on A1</dt><dd>${this.monitor ? e(this.plan?.a1Device ?? '') : 'Off'}</dd></dl><p>This preset sends only AUX to B2, disables other strips' B2 sends and Solo switches, sets AUX/B2 gains to 0 dB, and removes AUX sends to B1/A2/A3. Existing settings are saved for restoration.</p><details><summary>${changed.length} mixer parameters will change</summary><div class="routing-table-wrap"><table><thead><tr><th>Parameter</th><th>Before</th><th>After</th></tr></thead><tbody>${changed.map(c => `<tr><td>${e(c.parameter)}</td><td>${c.before}</td><td>${c.after}</td></tr>`).join('')}</tbody></table></div></details><div class="routing-actions">${action('back', 'Back', this.pending)}${action('apply', this.pending ? 'Applying…' : 'Apply connection', disable || !this.plan || !!issue || !!status?.backupPath, true)}</div></section>`;
      } else {
        const target = deviceLabel(this.b2Id) || 'Voicemeeter Out B2 / Voicemeeter AUX Output';
        body = `<section class="routing-step"><h4>4. Use your virtual microphone</h4>${route}<p class="${status?.routeReady ? 'routing-success' : 'routing-hint'}">${e(status?.message ?? 'Refresh the connection status.')}</p><p>In Discord, your game or recording app, select <strong>${e(target)}</strong> as the microphone. Start a stream in vocal-fast, speak, then refresh the levels below.</p><div class="routing-levels"><span>AUX input <strong>${levelDb(status?.auxLevel ?? null)}</strong></span><span>B2 output <strong>${levelDb(status?.b2Level ?? null)}</strong></span></div><p class="field-hint">Levels are snapshots from the mixer. Silence before starting a stream is expected. These levels do not prove which input a separate app selected.</p>${status?.backupPath ? `<p class="routing-backup">Restoration record: <span>${e(status.backupPath)}</span></p>` : ''}<div class="routing-actions">${action('studio', 'Open Studio')}${action('detect', 'Refresh route and levels', this.pending || !native)}${action('start', status?.running ? 'Open Banana' : 'Start Banana', disable || !status?.installed || !!status?.edition && status.edition !== 2)}${action('sound', 'Windows Sound', !native)}${action('restore', this.pending ? 'Restoring…' : 'Restore previous connection', disable || !status?.backupPath)}</div></section>`;
      }
    }
    return `<section id="${e(prefix)}" class="routing-wizard" aria-label="Virtual microphone setup"><div class="routing-heading">${icon('speaker', 18)}<div><h3>Virtual microphone setup</h3><p>Connect your converted voice to games, calls and recording apps.</p></div>${action(this.opened ? 'close' : 'open', this.opened ? 'Close guide' : 'Set up', this.pending)}</div>${!native && this.opened ? '<p class="routing-hint">The configuration assistant needs the Windows desktop application.</p>' : ''}${locked && this.opened ? '<p class="routing-hint">Stop the stream and finish pending configuration changes before applying or restoring a connection.</p>' : ''}${this.error ? `<p class="routing-error" role="alert">${e(this.error)}</p>` : ''}${this.notice ? `<p class="routing-success" role="status">${e(this.notice)}</p>` : ''}${this.opened ? `<ol class="routing-steps" aria-label="Setup steps">${['Install', 'Devices', 'Review', 'Use'].map((s,i) => `<li ${i===this.step ? 'aria-current="step"' : ''}><span>${i+1}</span>${s}</li>`).join('')}</ol>${body}` : ''}</section>`;
  }

  wire(locked: boolean): void {
    document.querySelectorAll<HTMLElement>('.routing-wizard').forEach(root => {
      root.querySelectorAll<HTMLButtonElement>('[data-routing-action]').forEach(button => on(button, 'click', () => {
        const key = button.dataset.routingAction;
        if (this.pending || button.disabled) return;
        if (key === 'close') { this.opened = false; this.deps.changed(); return; }
        if (key === 'open') { this.opened = true; if (this.deps.native()) void this.task(() => this.detect()); else this.deps.changed(); return; }
        if (key === 'next') { this.step = 1; this.deps.changed(); return; }
        if (key === 'back') { this.step = Math.max(0, this.step-1); this.plan = null; this.deps.changed(); return; }
        if (key === 'studio') { this.deps.studio(); return; }
        if (key === 'download' || key === 'manual' || key === 'sound') {
          void this.task(() => this.deps.invoke('routing_open_help', { help: key === 'sound' ? 'windowsSound' : key })); return;
        }
        if (key === 'detect') { void this.task(() => this.detect()); return; }
        if (locked || !this.deps.native()) return;
        if (key === 'start') {
          void this.task(async () => {
            this.observe(await this.deps.perform(() => this.deps.invoke<RoutingView>('routing_start_banana', { expectedRevision: this.deps.revision() })));
            this.notice = 'Banana launch requested. Choose A1 and detect again once it is ready.';
          });
        } else if (key === 'preview') {
          void this.task(async () => { this.plan = await this.deps.invoke<RoutingPlan>('routing_preview', { request: { monitor: this.monitor } }); this.step = 2; });
        } else if (key === 'apply' && this.plan) {
          const plan = this.plan;
          void this.task(async () => {
            const result = await this.deps.perform(() => this.deps.invoke<RoutingApplied>('routing_apply', { request: { route: plan.request, token: plan.token, captureId: this.captureId, renderId: this.renderId, b2Id: this.b2Id, expectedRevision: this.deps.revision() } }));
            this.deps.completed(result); this.observe(result.view); this.plan = null; this.step = 3;
            this.notice = 'Connection saved. Choose B2 as the microphone in your target app.';
          });
        } else if (key === 'restore') {
          void this.task(async () => {
            const result = await this.deps.perform(() => this.deps.invoke<RoutingApplied>('routing_restore', { expectedRevision: this.deps.revision() }));
            this.deps.completed(result); this.observe(result.view); this.plan = null; this.step = 0;
            this.notice = 'Previous mixer routing and vocal-fast devices restored.';
          });
        }
      }));
      root.querySelectorAll<HTMLInputElement | HTMLSelectElement>('[data-routing-field]').forEach(control => on(control, 'change', () => {
        if (locked || this.pending) return;
        const field = control.dataset.routingField;
        if (field === 'monitor') this.monitor = (control as HTMLInputElement).checked;
        else if (field === 'captureId' || field === 'renderId' || field === 'b2Id') this[field] = control.value;
        this.plan = null; this.deps.changed();
      }));
    });
  }
}
