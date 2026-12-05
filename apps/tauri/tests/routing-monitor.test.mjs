import test from 'node:test';
import assert from 'node:assert/strict';
import { RoutingMonitor } from '../src/routing-monitor.ts';

function fixture() {
  const timers = new Map();
  const pending = [];
  const accepted = [];
  const errors = [];
  let id = 0;
  const monitor = new RoutingMonitor(
    () => new Promise((resolve, reject) => pending.push({resolve, reject})),
    value => accepted.push(value), error => errors.push(error),
    {set(callback) { timers.set(++id, callback); return id; }, clear(handle) { timers.delete(handle); }},
  );
  const tick = () => {
    const [handle, callback] = timers.entries().next().value;
    timers.delete(handle); callback();
  };
  return {monitor, timers, pending, accepted, errors, tick};
}
const settled = () => new Promise(resolve => setImmediate(resolve));

test('routing monitor keeps slow reads sequential and stops its timer when hidden', async () => {
  const f = fixture();
  f.monitor.setEnabled(true); f.monitor.setEnabled(true);
  assert.equal(f.timers.size, 1);
  f.tick();
  assert.equal(f.pending.length, 1);
  assert.equal(f.timers.size, 0, 'no additional tick while the read is pending');
  f.pending[0].resolve('ready'); await settled();
  assert.deepEqual(f.accepted, ['ready']);
  assert.equal(f.timers.size, 1);
  f.monitor.setEnabled(false);
  assert.equal(f.timers.size, 0);
});

test('leaving and reopening routing discards late replies without overlapping reads', async () => {
  const f = fixture();
  f.monitor.setEnabled(true); f.tick();
  f.monitor.setEnabled(false); f.monitor.setEnabled(true);
  assert.equal(f.timers.size, 0);
  f.pending[0].resolve('stale'); await settled();
  assert.deepEqual(f.accepted, []);
  assert.equal(f.timers.size, 1);
  f.tick(); f.pending[1].resolve('fresh'); await settled();
  assert.deepEqual(f.accepted, ['fresh']);
});

test('routing monitor reports read failures and retries without an unbounded queue', async () => {
  const f = fixture();
  f.monitor.setEnabled(true); f.tick();
  f.pending[0].reject(new Error('disconnected')); await settled();
  assert.equal(f.errors.length, 1);
  assert.equal(f.timers.size, 1);
  f.tick(); f.monitor.setEnabled(false);
  f.pending[1].reject(new Error('late')); await settled();
  assert.equal(f.errors.length, 1);
  assert.equal(f.timers.size, 0);
});
