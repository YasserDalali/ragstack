import { describe, expect, it } from 'vitest';
import { marksFor, type Event } from './steps';

const events: Event[] = [
  ['facts', { candidates: [{ s_id: 'a', o_id: 'b' }] }],
  ['filter', { kept: [{ s_id: 'a', o_id: 'c' }] }],
  ['seeds', { weights: { a: 1 } }],
  ['ppr', { scores: { a: 2, b: 1 } }],
  ['result', { chunks: [{ chunk: 'd' }] }],
];

describe('marksFor', () => {
  it('rings only what the steps up to the focus touched', () => {
    const m = marksFor(events, 'filter');
    expect(m.a.c).toBe('var(--green)'); expect(m.b.c).toBe('var(--yellow)'); expect(m.c.c).toBe('var(--green)'); expect(m.d).toBeUndefined();
  });
  it('adds PageRank mass relative to the top node, and the returned documents', () => {
    const m = marksFor(events, 'result');
    expect(m.a.pr).toBeCloseTo(0.9); expect(m.b.pr).toBeCloseTo(0.45); expect(m.d.c).toBe('var(--red)');
  });
});
