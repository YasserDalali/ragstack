import { describe, expect, it } from 'vitest';
import { clip, ms, pct, plural, score, usd } from '../format';

describe('format', () => {
  it('shows milliseconds, and seconds once a step is slow', () => {
    expect(ms(0.4)).toBe('<1 ms'); expect(ms(12.4)).toBe('12 ms'); expect(ms(1500)).toBe('1.50 s'); expect(ms(null)).toBe('');
  });
  it('formats money, scores and counts', () => {
    expect(usd(0)).toBe('n/a'); expect(usd(0.00123)).toBe('$0.00123'); expect(score(0.4567)).toBe('0.457'); expect(score(12.345)).toBe('12.35'); expect(plural(1, 'user')).toBe('1 user'); expect(plural(2, 'user')).toBe('2 users');
  });
  it('clips long text and keeps a bar visible for small values', () => {
    expect(clip('abcdef', 4)).toBe('abc…'); expect(pct(0, 10)).toBe(3); expect(pct(5, 10)).toBe(50); expect(pct(1, 0)).toBe(0);
  });
});
