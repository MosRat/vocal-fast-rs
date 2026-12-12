import morphdom from 'morphdom';

const renderedMarkup = new WeakMap<HTMLElement, { markup: string; extras: readonly unknown[] }>();
const eventBindings = new WeakMap<HTMLElement, Map<string, EventListener>>();

/** Keep controls, focus, scroll positions and animations alive across snapshots. */
export function patchView(target: HTMLElement, markup: string, extras: readonly unknown[] = [], prepare?: (view: HTMLElement) => void): boolean {
  const previous = renderedMarkup.get(target);
  if (previous?.markup === markup && previous.extras.length === extras.length && extras.every((value, i) => value === previous.extras[i])) return false;
  const next = target.cloneNode(false) as HTMLElement;
  next.innerHTML = markup;
  prepare?.(next);
  morphdom(target, next, {
    childrenOnly: true,
    onBeforeElUpdated(from, to) {
      if (from.hasAttribute('data-clock-active') && from.getAttribute('data-clock-active') === 'true'
        && from.getAttribute('data-clock-start') === to.getAttribute('data-clock-start')
        && from.getAttribute('data-elapsed') === to.getAttribute('data-elapsed')) return false;
      if (from instanceof HTMLDetailsElement && to instanceof HTMLDetailsElement) to.open = from.open;
      return !from.isEqualNode(to);
    },
  });
  renderedMarkup.set(target, { markup, extras });
  return true;
}

/** Replace a binding when a retained node is rendered again. */
export function on<K extends keyof HTMLElementEventMap>(
  target: HTMLElement | null,
  type: K,
  handler: (event: HTMLElementEventMap[K]) => unknown,
): void {
  if (!target) return;
  let bindings = eventBindings.get(target);
  if (!bindings) {
    bindings = new Map();
    eventBindings.set(target, bindings);
  }
  const previous = bindings.get(type);
  if (previous) target.removeEventListener(type, previous);
  const listener = handler as EventListener;
  target.addEventListener(type, listener);
  bindings.set(type, listener);
}
