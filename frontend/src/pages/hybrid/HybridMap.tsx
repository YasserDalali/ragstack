import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { clip } from '@/lib/format';

export interface MapNode { id: string; label: string; text: string; acl: string; source: string; index: number; tokens: number; x: number; y: number; dx: number; dy: number }
export interface View { k: number; x: number; y: number }
export interface Mark { kind: 'dense' | 'sparse' | 'fuse' | 'result'; n: number }
export const FIT: View = { k: 1, x: 0, y: 0 };
export const KIND = { dense: '#0088FF', sparse: '#FF8D28', fuse: '#CB30E0', result: '#0088FF' };

const CARD_AT = 1.5;  // zoom level where pills open into cards
const PILL_H = 22, CARD_W = 168, CARD_H = 54;

/** Labels are boxes, so nudge overlapping ones apart a little. Neighbourhoods stay; exact distances do not. */
export function spread(nodes: MapNode[]): MapNode[] {
  const hx = 0.33, hy = 0.09;
  nodes.forEach((n) => { n.dx = n.x; n.dy = n.y; });
  for (let it = 0; it < 160; it++) {
    let moved = false;
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i], b = nodes[j], ox = 2 * hx - Math.abs(a.dx - b.dx), oy = 2 * hy - Math.abs(a.dy - b.dy);
      if (ox <= 0 || oy <= 0) continue;
      moved = true;
      if (oy / (2 * hy) <= ox / (2 * hx)) { const d = ((a.dy < b.dy) || (a.dy === b.dy && i < j) ? -1 : 1) * (oy / 2 + 0.002); a.dy += d; b.dy -= d; }
      else { const d = ((a.dx < b.dx) || (a.dx === b.dx && i < j) ? -1 : 1) * (ox / 2 + 0.002); a.dx += d; b.dx -= d; }
    }
    if (!moved) break;
  }
  return nodes;
}

/** Zoom about a point (relative to the centre of the map). */
export function zoomView(v: View, f: number, px = 0, py = 0): View {
  const k = Math.min(8, Math.max(0.4, v.k * f)), r = k / v.k;
  return { k, x: px - (px - v.x) * r, y: py - (py - v.y) * r };
}

export function HybridMap({ nodes, colors, marks, selected, view, onView, query, showLines, onOpen, onHover, onClear }: {
  nodes: MapNode[]; colors: Record<string, string>; marks: Record<string, Mark>; selected: string | null; view: View; onView: (v: View) => void;
  query: number[] | null; showLines: boolean; onOpen: (id: string) => void; onHover: (id: string | null, x: number, y: number) => void; onClear: () => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const moved = useRef(false);
  const viewRef = useRef(view); viewRef.current = view;
  const [dragging, setDragging] = useState(false);
  useLayoutEffect(() => {
    const el = svg.current!; const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight })); ro.observe(el);
    setSize({ w: el.clientWidth, h: el.clientHeight }); return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const el = svg.current!;
    const wheel = (e: WheelEvent) => { e.preventDefault(); const r = el.getBoundingClientRect(); onView(zoomView(viewRef.current, Math.exp(-e.deltaY * 0.0016), e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2)); };
    el.addEventListener('wheel', wheel, { passive: false }); return () => el.removeEventListener('wheel', wheel);
  }, [onView]);

  // Size the map so every label box fits: the farthest point plus half a label, with room for the floating controls.
  const ex = Math.max(0.4, ...nodes.map((n) => Math.abs(n.dx) + 0.36)), ey = Math.max(0.4, ...nodes.map((n) => Math.abs(n.dy) + 0.1));
  const base = Math.min((size.w - 24) / (2 * ex), (size.h - 150) / (2 * ey));
  const s = base * view.k, cx = size.w / 2 + view.x, cy = size.h / 2 + view.y;
  const big = view.k >= CARD_AT, any = Object.keys(marks).length > 0;
  const P = (n: MapNode) => [cx + n.dx * s, cy + n.dy * s] as const;
  const ordered = [...nodes].sort((a, b) => (+!!marks[a.id] - +!!marks[b.id]) || (+(selected === a.id) - +(selected === b.id)));

  const startDrag = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    const x0 = e.clientX, y0 = e.clientY, v0 = viewRef.current; moved.current = false;
    const move = (m: PointerEvent) => {
      const dx = m.clientX - x0, dy = m.clientY - y0;
      if (!moved.current && Math.abs(dx) + Math.abs(dy) > 4) { moved.current = true; setDragging(true); onHover(null, 0, 0); }
      if (moved.current) onView({ ...v0, x: v0.x + dx, y: v0.y + dy });
    };
    const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); setDragging(false); };
    addEventListener('pointermove', move); addEventListener('pointerup', up);
  };
  const key = (e: React.KeyboardEvent) => {
    const step = ({ ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] } as Record<string, number[]>)[e.key];
    if (step) { e.preventDefault(); onView({ ...view, x: view.x + step[0], y: view.y + step[1] }); }
    else if (e.key === '+' || e.key === '=') onView(zoomView(view, 1.25)); else if (e.key === '-') onView(zoomView(view, 0.8)); else if (e.key === '0') onView(FIT);
  };

  return (
    <svg ref={svg} tabIndex={0} role="img" aria-label="Documents placed by semantic similarity" className={dragging ? 'drag' : ''}
      onPointerDown={startDrag} onKeyDown={key} onClick={(e) => { if (e.target === e.currentTarget && !moved.current) onClear(); }}>
      {query && showLines && nodes.filter((n) => marks[n.id]).map((n) => { const [x1, y1] = P(n);
        return <line key={'l' + n.id} x1={cx + query[0] * s} y1={cy + query[1] * s} x2={x1} y2={y1} stroke="#0088FF" strokeOpacity=".35" strokeDasharray="4 4" />; })}
      {ordered.map((n) => {
        const [x, y] = P(n), hit = marks[n.id], color = colors[n.acl] ?? '#8E8E93', sel = selected === n.id;
        const w = big ? CARD_W : Math.min(136, 6.3 * Math.min(n.label.length, 20) + 30), h = big ? CARD_H : PILL_H;
        const x0 = x - w / 2, y0 = y - h / 2, op = any && !hit ? 0.35 : 1;
        const ev = { onClick: () => { if (!moved.current) onOpen(n.id); }, onMouseEnter: (e: React.MouseEvent) => { if (!dragging) onHover(n.id, e.clientX, e.clientY); }, onMouseMove: (e: React.MouseEvent) => onHover(n.id, e.clientX, e.clientY), onMouseLeave: () => onHover(null, 0, 0) };
        return (
          <g key={n.id}>
            {hit && <rect x={x0 - 4} y={y0 - 4} width={w + 8} height={h + 8} rx={big ? 13 : h / 2 + 4} fill={KIND[hit.kind]} fillOpacity=".14" stroke={KIND[hit.kind]} strokeWidth="2" pointerEvents="none" />}
            {big
              ? <g className={'pt' + (sel ? ' sel' : '')} opacity={op} transform={`translate(${x0},${y0})`} {...ev}>
                  <foreignObject width={w} height={h}><div className="nodecard" style={{ ['--c' as string]: color }}><b>{n.label}</b><span>{n.text}</span></div></foreignObject>
                </g>
              : <g className={'pt pill' + (sel ? ' sel' : '')} opacity={op} transform={`translate(${x0},${y0})`} {...ev}>
                  <rect className="bg" width={w} height={h} rx={h / 2} /><circle cx="12" cy={h / 2} r="4.5" fill={color} />
                  <text x="22" y={h / 2 + 4}>{clip(n.label, 20)}</text>
                </g>}
            {hit && <g transform={`translate(${x0 - 2},${y0 - 2})`} pointerEvents="none">
              <circle r="9" fill={KIND[hit.kind]} stroke="var(--card)" strokeWidth="1.5" />
              <text y="3.8" textAnchor="middle" style={{ fontSize: 10, fontWeight: 700, fill: 'var(--card)', stroke: 'none' }}>{hit.n}</text></g>}
          </g>
        );
      })}
      {query && (() => { const x = cx + query[0] * s, y = cy + query[1] * s, e = x > size.w - 190; return (
        <g pointerEvents="none">
          <g transform={`translate(${x},${y})`}><circle r="17" fill="#FF383C" fillOpacity=".14" />
            <path d="M0-9l2.6 5.6 6.1.7-4.5 4.2 1.2 6-5.4-3-5.4 3 1.2-6-4.5-4.2 6.1-.7z" fill="#FF383C" stroke="var(--card)" strokeWidth="1.2" /></g>
          <text className="maplbl" textAnchor={e ? 'end' : 'start'} x={e ? x - 14 : x + 14} y={y + 22}>Your question</text>
        </g>); })()}
    </svg>
  );
}

