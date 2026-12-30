import { useCallback, useState } from 'react';

/** Runs one async job at a time. `busy` is true while it runs; a second call during that time is ignored. */
export function useLock() {
  const [busy, setBusy] = useState(false);
  const lock = useCallback(async (fn: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    try { await fn(); } finally { setBusy(false); }
  }, [busy]);
  return [busy, lock] as const;
}
