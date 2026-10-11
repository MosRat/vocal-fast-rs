import type { AudioDeviceCatalog, AudioDeviceInfo, GuiConfig, Snapshot } from './types.ts';

export interface RoutingRequest { monitor: boolean; a1DeviceId: string | null }
export interface A1Output { id: string; name: string; hardwareId: string; driver: 'mme' | 'wdm' | 'ks' | 'asio' }
export interface ParameterChange { parameter: string; before: number; after: number }
export interface RoutingConflict { parameter: string; current: number | null; original: number; applied: number }
export interface RoutingDeviation { parameter: string; current: number | null; expected: number }
export interface RoutingPlan { request: RoutingRequest; changes: ParameterChange[]; a1Device: string; a1DeviceId: string; token: string }
export interface RouteSelection { captureId: string | null; renderId: string | null; b2Id?: string | null }
export interface RoutingStatus {
  supported: boolean; installed: boolean; running: boolean; edition: number | null;
  version: string | null; installationDirectory: string | null; message: string;
  a1Device: string | null; a1DeviceId: string | null; a1Devices: A1Output[]; routeReady: boolean; monitor: boolean;
  auxLevel: number | null; b2Level: number | null; backupPath: string | null;
  selection: { before: RouteSelection; after: RouteSelection } | null;
  routeChanges: RoutingDeviation[];
  restoreConflicts: RoutingConflict[]; restoreDeviceConflicts: RoutingStringConflict[];
}
export interface RoutingStringConflict { parameter: string; current: string | null; original: string | null; applied: string | null }
export interface RoutingView { status: RoutingStatus; devices: AudioDeviceCatalog }
export interface RoutingApplied { snapshot: Snapshot; view: RoutingView }
export type EndpointRole = 'physical' | 'auxPlayback' | 'b2Recording' | 'virtual';

export function endpointRole(device: Pick<AudioDeviceInfo, 'name' | 'input' | 'output'>): EndpointRole {
  const name = device.name.toLowerCase();
  if (device.output && (name.includes('voicemeeter aux input') || name.includes('voicemeeter in 7'))) return 'auxPlayback';
  if (device.input && (name.includes('voicemeeter out b2') || name.includes('voicemeeter.out b2') || name.includes('voicemeeter aux output'))) return 'b2Recording';
  if (['voicemeeter', 'vb-audio', 'cable input', 'cable output'].some(part => name.includes(part))) return 'virtual';
  return 'physical';
}

export function routingDeviceIssue(devices: AudioDeviceInfo[], captureId: string, renderId: string, b2Id: string): string | null {
  const capture = devices.find(d => d.id === captureId && d.input && endpointRole(d) === 'physical');
  if (!capture) return 'Select a physical microphone. A virtual return could create an audio loop.';
  if (!devices.some(d => d.id === renderId && d.output && endpointRole(d) === 'auxPlayback')) return 'Choose the Voicemeeter AUX playback device.';
  if (!devices.some(d => d.id === b2Id && d.input && endpointRole(d) === 'b2Recording')) return 'Choose the B2 virtual microphone. Install Banana and reboot if it is missing.';
  return null;
}

export function levelDb(level: number | null): string {
  if (level === null || !Number.isFinite(level) || level < 0) return 'Unavailable';
  return level > 0 ? `${(20 * Math.log10(level)).toFixed(1)} dBFS` : 'Silence';
}

export function routingValue(value: number | null): string {
  return value === null || !Number.isFinite(value) ? 'Invalid' : value.toString();
}

/** Mixer readiness alone does not establish a working app-to-device path. */
export function routingConnectionIssue(status: RoutingStatus, devices: AudioDeviceInfo[], config: Pick<GuiConfig, 'inputDevice' | 'outputDevice'>): string | null {
  const selection = status.selection?.after;
  if (!selection) return null;
  const b2 = devices.filter(d => endpointRole(d) === 'b2Recording');
  if (!selection.b2Id && b2.length > 1) {
    return 'This older connection record does not identify B2. Restore it and set up again to select the target microphone.';
  }
  const issue = routingDeviceIssue(devices, selection.captureId ?? '', selection.renderId ?? '',
    selection.b2Id ?? (b2.length === 1 ? b2[0].id : ''));
  if (issue) return issue;
  if (config.inputDevice !== selection.captureId || config.outputDevice !== selection.renderId) {
    return 'vocal-fast devices differ from the saved connection. Restore the saved capture/render selections in Audio routing before using this connection.';
  }
  return null;
}
