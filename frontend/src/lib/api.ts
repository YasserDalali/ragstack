/** The only place the UI talks to the server. Every call is scoped to the project in the page address. */
export const currentProject = () => new URLSearchParams(location.search).get('project') ?? '';

export function withProject(path: string, extra: Record<string, string | number | boolean | null | undefined> = {}): string {
  const u = new URL(path, location.origin);
  const p = currentProject();
  if (p) u.searchParams.set('project', p);
  for (const [k, v] of Object.entries(extra)) if (v !== undefined && v !== null) u.searchParams.set(k, String(v));
  return u.pathname + u.search;
}

export async function json<T = any>(url: string, opts?: RequestInit): Promise<T> {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(((await r.json().catch(() => ({}))) as { detail?: string }).detail || r.statusText);
  return r.json() as Promise<T>;
}

export const post = <T = any>(url: string, body?: unknown) =>
  json<T>(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });

type Handlers = Record<string, (data: any) => void>;

/** Server-sent events. Resolves when the stream ends, whether it finished, failed or dropped. */
export function stream(url: string, on: Handlers): { done: Promise<void>; close: () => void } {
  let es: EventSource;
  const done = new Promise<void>((resolve) => {
    es = new EventSource(url);
    const end = () => { es.close(); resolve(); };
    for (const name of Object.keys(on)) if (name !== 'error') es.addEventListener(name, (e) => on[name](JSON.parse((e as MessageEvent).data)));
    es.addEventListener('done', end);
    es.addEventListener('error', (e) => { const m = e as MessageEvent; if (m.data) on.error?.(JSON.parse(m.data)); end(); });
    es.onerror = end;
  });
  return { done, close: () => es?.close() };
}
