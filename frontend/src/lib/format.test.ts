import assert from 'node:assert/strict';
import { test } from 'node:test';
import { clip, ms, pct, plural, score, usd } from './format.ts';

test('shows milliseconds, and seconds once a step is slow', () => {
  assert.deepEqual([0.4, 12.4, 1500, null].map(ms), ['<1 ms', '12 ms', '1.50 s', '']);
});

test('formats money, scores and counts', () => {
  assert.deepEqual([0, 0.00123].map(usd), ['n/a', '$0.00123']);
  assert.deepEqual([0.4567, 12.345].map(score), ['0.457', '12.35']);
  assert.deepEqual([plural(1, 'user'), plural(2, 'user')], ['1 user', '2 users']);
});

test('clips long text and keeps a bar visible for small values', () => {
  assert.equal(clip('abcdef', 4), 'abc…');
  assert.deepEqual([pct(0, 10), pct(5, 10), pct(1, 0)], [3, 50, 0]);
});
