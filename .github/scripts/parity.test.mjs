import assert from 'node:assert/strict';
import test from 'node:test';
import { reconcile, required } from './parity.mjs';

const done = { state: 'closed', state_reason: 'completed' };
const body = required.map(id => '- [x] #' + id + ' task').join('\r\n');
const children = new Map(required.map(id => [id, done]));

test('all completed closes, preserving notes and line endings, then no-op', () => {
  const text = 'Notes\r\n' + body;
  const { patch } = reconcile({ state: 'open', body: text.replace('[x]', '[ ]') }, children);
  assert.deepEqual(patch, { ...done, body: text });
  assert.deepEqual(reconcile(patch, children).patch, {});
});

test('manual checks cannot bypass open, not planned or reopened work', () => {
  for (const status of [{ state: 'open' }, { state: 'closed', state_reason: 'not_planned' }]) {
    const tasks = new Map(children).set(required[0], status);
    const { patch } = reconcile({ ...done, body }, tasks);
    assert.equal(patch.state, 'open');
    assert.equal(patch.body, body.replace('[x]', '[ ]'));
  }
});

test('removed, duplicated and additional tasks prevent closure', () => {
  for (const text of [body.slice(10), body.replace('#1339', '#1340'), body + '\n- [ ] extra']) {
    const result = reconcile({ state: 'open', body: text }, children);
    assert.equal(result.valid, false);
    assert.deepEqual(result.patch, {});
  }
});

test('missing lookup or pull request cannot satisfy a requirement', () => {
  for (const child of [undefined, { ...done, pull_request: {} }]) {
    const tasks = new Map(children).set(required[0], child);
    assert.equal(reconcile({ state: 'open', body }, tasks).patch.state, undefined);
  }
});

test('the workflow listens for every tracked child', async () => {
  const { readFile } = await import('node:fs/promises');
  const workflow = await readFile(new URL('../workflows/parity.yml', import.meta.url), 'utf8');
  assert.ok(workflow.includes("fromJSON('" + JSON.stringify(required) + "')"));
});
