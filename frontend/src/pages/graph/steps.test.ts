import assert from 'node:assert/strict';
import { test } from 'node:test';
import { marksFor, type Event } from './steps.ts';

const events: Event[] = [
  ['facts', { candidates: [{ s_id: 'a', o_id: 'b' }] }],
  ['filter', { kept: [{ s_id: 'a', o_id: 'c' }] }],
  ['seeds', { weights: { a: 1 } }],
  ['ppr', { scores: { a: 2, b: 1 } }],
  ['result', { chunks: [{ chunk: 'd' }] }],
];

test('rings only what the steps up to the focus touched', () => {
  const m = marksFor(events, 'filter');
  assert.deepEqual([m.a.c, m.b.c, m.c.c], ['var(--green)', 'var(--yellow)', 'var(--green)']);
  assert.equal(m.d, undefined);
});

test('adds PageRank mass relative to the top node, and the returned documents', () => {
  const m = marksFor(events, 'result');
  assert.ok(Math.abs(m.a.pr! - 0.9) < 1e-9 && Math.abs(m.b.pr! - 0.45) < 1e-9);
  assert.equal(m.d.c, 'var(--red)');
});
