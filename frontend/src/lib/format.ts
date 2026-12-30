export const ms = (n?: number | null): string => (n == null ? '' : n >= 1000 ? (n / 1000).toFixed(2) + ' s' : n < 1 ? '<1 ms' : Math.round(n) + ' ms');
export const usd = (n?: number | null): string => (n ? '$' + (n < 0.01 ? n.toFixed(5) : n.toFixed(4)) : 'n/a');
export const score = (n?: number | null): string => (n == null ? '' : n.toFixed(n < 1 ? 3 : 2));
export const clip = (t: string, n: number): string => (t.length > n ? t.slice(0, n - 1) + '…' : t);
export const plural = (n: number, w: string): string => `${n} ${w}${n === 1 ? '' : 's'}`;
export const pct = (v: number, max: number): number => (max > 0 ? Math.max(3, (v / max) * 100) : 0);
