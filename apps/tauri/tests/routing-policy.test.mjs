import test from 'node:test';
import assert from 'node:assert/strict';
import { endpointRole, routingDeviceIssue, levelDb } from '../src/routing-types.ts';
const device = (id,name,input,output) => ({id,name,input,output});
test('Voicemeeter labels are matched by Windows endpoint direction', () => {
  for (const name of ['Voicemeeter AUX Input', 'Voicemeeter In 7']) assert.equal(endpointRole(device('aux',name,false,true)), 'auxPlayback');
  for (const name of ['Voicemeeter AUX Output', 'Voicemeeter Out B2', 'Voicemeeter.out B2']) assert.equal(endpointRole(device('b2',name,true,false)), 'b2Recording');
  assert.equal(endpointRole(device('wrong','Voicemeeter AUX Input',true,false)), 'virtual');
  assert.equal(endpointRole(device('usb','USB Microphone',true,false)), 'physical');
});
test('wizard rejects virtual capture loops, absent and wrong-direction endpoints', () => {
  const devices = [device('mic','USB Microphone',true,false), device('aux','Voicemeeter AUX Input',false,true), device('b2','Voicemeeter Out B2',true,false)];
  assert.equal(routingDeviceIssue(devices,'mic','aux','b2'),null);
  assert.match(routingDeviceIssue(devices,'b2','aux','b2'),/physical microphone/);
  assert.match(routingDeviceIssue(devices,'mic','b2','b2'),/AUX playback/);
  assert.match(routingDeviceIssue(devices,'mic','aux','absent'),/B2 virtual/);
});
test('level snapshots report silence and unavailable separately', () => {
  assert.equal(levelDb(0),'Silence');
  assert.equal(levelDb(null),'Unavailable');
  assert.equal(levelDb(NaN),'Unavailable');
  assert.equal(levelDb(0.1),'-20.0 dBFS');
});
