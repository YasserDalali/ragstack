import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Icon } from '@/lib/icons';
import { Link } from '@/lib/router';
import { cx } from './controls';

/** The top bar of every page: brand mark, breadcrumbs, then whatever the page puts on the right. */
export function AppHeader({ crumbs, children, wordmark }: { crumbs?: ReactNode; children?: ReactNode; wordmark?: boolean }) {
  return (
    <header className="app-header">
      <Link to="/" className={cx('brand', wordmark && 'full')} aria-label="RagStack, home">
        <img src={wordmark ? '/static/logo.svg' : '/static/mark.svg'} alt="RagStack" />
      </Link>
      {crumbs && <nav className="crumbs">{crumbs}</nav>}
      <span className="grow" />
      {children}
    </header>
  );
}

export function BackLink({ to = '/', children }: { to?: string; children: ReactNode }) {
  return <Link to={to} className="backlink"><Icon name="chevron-left" size={18} />{children}</Link>;
}

/* ---------- resizable, hideable panels ---------- */
export interface PanelDef { id: string; w?: number; min?: number; max?: number; label?: string }
interface Saved { [id: string]: { w?: number; hidden?: boolean } }

export function usePanels(storageKey: string, defs: PanelDef[]) {
  const key = 'rs-panels:' + storageKey;
  const [saved, setSaved] = useState<Saved>(() => { try { return JSON.parse(localStorage.getItem(key) || '{}'); } catch { return {}; } });
  const update = useCallback((fn: (s: Saved) => Saved) => setSaved((s) => { const n = fn(s); localStorage.setItem(key, JSON.stringify(n)); return n; }), [key]);
  const def = (id: string) => defs.find((d) => d.id === id)!;
  return useMemo(() => ({
    defs,
    width: (id: string) => saved[id]?.w ?? def(id).w ?? 0,
    hidden: (id: string) => !!saved[id]?.hidden,
    toggle: (id: string) => update((s) => ({ ...s, [id]: { ...s[id], hidden: !s[id]?.hidden } })),
    setWidth: (id: string, w: number) => update((s) => ({ ...s, [id]: { ...s[id], w } })),
    reset: (id: string) => update((s) => ({ ...s, [id]: { ...s[id], w: undefined } })),
  }), [saved, update]);
}
export type Panels = ReturnType<typeof usePanels>;

/** Panels in a row. Sized panels (those with a width) can be dragged and hidden; the others share what is left. */
export function PanelLayout({ panels, slots, onLayout }: { panels: Panels; slots: { id: string; node: ReactNode }[]; onLayout?: () => void }) {
  const root = useRef<HTMLDivElement>(null);
  const [rootW, setRootW] = useState(1200);
  const sized = (id: string) => !!panels.defs.find((d) => d.id === id)?.w;
  useLayoutEffect(() => {
    const el = root.current!; const ro = new ResizeObserver(() => setRootW(el.clientWidth)); ro.observe(el); setRootW(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  const visible = slots.filter((s) => !panels.hidden(s.id));
  const room = (id: string) => rootW - 32 - 360 - visible.filter((o) => sized(o.id) && o.id !== id).reduce((a, o) => a + panels.width(o.id) + 16, 0) - 16;
  const clamp = (id: string, w: number) => { const d = panels.defs.find((p) => p.id === id)!; return Math.max(d.min ?? 240, Math.min(w, d.max ?? 720, room(id))); };

  const cols: string[] = []; const out: ReactNode[] = [];
  visible.forEach((s, i) => {
    cols.push(sized(s.id) ? clamp(s.id, panels.width(s.id)) + 'px' : 'minmax(0,1fr)');
    out.push(<div key={s.id} className="panel-slot" data-panel={s.id}>{s.node}</div>);
    const next = visible[i + 1];
    if (next) {
      const target = sized(s.id) ? s.id : sized(next.id) ? next.id : null;
      if (target) {
        cols.push('16px');
        out.push(<Gutter key={'g' + s.id} dir={sized(s.id) ? 1 : -1} width={() => clamp(target, panels.width(target))}
          onDrag={(w) => panels.setWidth(target, clamp(target, w))} onReset={() => panels.reset(target)} />);
      }
    }
  });
  const colKey = cols.join(' ');
  useEffect(() => { onLayout?.(); }, [colKey]);  // sizes changed: let the page re-fit its canvas
  return <div ref={root} className="workspace" style={{ gridTemplateColumns: cols.join(' ') }}>{out}</div>;
}

function Gutter({ dir, width, onDrag, onReset }: { dir: 1 | -1; width: () => number; onDrag: (w: number) => void; onReset: () => void }) {
  const [drag, setDrag] = useState(false);
  const start = useRef({ x: 0, w: 0 });
  return (
    <div className={cx('gutter', drag && 'drag')} role="separator" aria-orientation="vertical" tabIndex={0} title="Drag to resize. Double-click to reset."
      onPointerDown={(e) => { e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId); start.current = { x: e.clientX, w: width() }; setDrag(true); document.body.classList.add('resizing'); }}
      onPointerMove={(e) => { if (drag) onDrag(start.current.w + dir * (e.clientX - start.current.x)); }}
      onPointerUp={() => { setDrag(false); document.body.classList.remove('resizing'); }}
      onPointerCancel={() => { setDrag(false); document.body.classList.remove('resizing'); }}
      onDoubleClick={onReset}
      onKeyDown={(e) => { const d = e.key === 'ArrowLeft' ? -16 : e.key === 'ArrowRight' ? 16 : 0; if (d) { e.preventDefault(); onDrag(width() + dir * d); } }} />
  );
}
