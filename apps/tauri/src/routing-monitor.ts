export interface RoutingMonitorClock {
  set(callback: () => void, delayMs: number): unknown;
  clear(handle: unknown): void;
}

/** One sequential read at a time, with no background work in hidden views.
 * Epochs discard late replies after leaving and reopening the assistant. */
export class RoutingMonitor<T> {
  private enabled = false;
  private epoch = 0;
  private timer: unknown = undefined;
  private inFlight = false;
  private readonly read: () => Promise<T>;
  private readonly accept: (value: T) => void;
  private readonly failed: (error: unknown) => void;
  private readonly clock: RoutingMonitorClock;
  private readonly intervalMs: number;

  constructor(
    read: () => Promise<T>,
    accept: (value: T) => void,
    failed: (error: unknown) => void,
    clock: RoutingMonitorClock,
    intervalMs = 1000,
  ) {
    this.read = read;
    this.accept = accept;
    this.failed = failed;
    this.clock = clock;
    this.intervalMs = intervalMs;
  }

  setEnabled(enabled: boolean): void {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    this.epoch++;
    if (this.timer !== undefined) this.clock.clear(this.timer);
    this.timer = undefined;
    this.schedule();
  }

  private schedule(): void {
    if (!this.enabled || this.inFlight || this.timer !== undefined) return;
    this.timer = this.clock.set(() => {
      this.timer = undefined;
      void this.poll();
    }, this.intervalMs);
  }

  private async poll(): Promise<void> {
    if (!this.enabled || this.inFlight) return;
    this.inFlight = true;
    const epoch = this.epoch;
    try {
      const value = await this.read();
      if (this.enabled && this.epoch === epoch) this.accept(value);
    } catch (error) {
      if (this.enabled && this.epoch === epoch) this.failed(error);
    } finally {
      this.inFlight = false;
      this.schedule();
    }
  }
}
