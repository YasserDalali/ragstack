/** The graph picture: a force layout drawn straight into SVG. It is imperative on purpose. Hundreds of nodes move
 * every frame, so React renders the chrome around it and this class owns the nodes, edges, view and animation. */
const NS = 'http://www.w3.org/2000/svg';
const el = (tag: string, attrs: Record<string, string | number> = {}, parent?: Element) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, String(attrs[k]));
  parent?.appendChild(e);
  return e;
};
const pair = (a: string, b: string) => (a < b ? a + '|' + b : b + '|' + a);

export interface RawNode { id: string; label: string; kind: 'chunk' | 'phrase'; degree: number; hidden?: boolean; text?: string; facts: string[]; passages: string[] }
export interface RawEdge { a: string; b: string; kind: 'mention' | 'fact' | 'synonym'; hidden?: boolean; score?: number; facts?: { fact: string; from: string }[] }
export interface RawGraph { nodes: RawNode[]; edges: RawEdge[]; truncated?: boolean }
export interface GNode extends RawNode { x: number; y: number; vx: number; vy: number; pr: number; r: number; pin: boolean; born: number; flash?: number; el: SVGElement; tx: SVGTextElement }
export interface GEdge extends RawEdge { s?: GNode; t?: GNode; el: SVGLineElement; hit: SVGLineElement }
export type Marks = Record<string, { c: string; w: number; pr?: number }>;
export type Hover = { node: string } | { edge: string } | null;
export interface Focus { set: Set<string>; dim: boolean; auto?: boolean; label: string }
export interface View { x: number; y: number; k: number }
export interface Callbacks { onHover: (h: Hover, clientX: number, clientY: number) => void; onManual: () => void }

const LAYOUT = { gap: 34, rep: 9000, grav: 0.0004, chunkGap: 300, chunkRep: 14 };
const SPRING: Record<string, [number, number]> = { mention: [0.05, 48], fact: [0.02, 80], synonym: [0.003, 170] }; // [strength, rest length]

export class GraphEngine {
  nodes: GNode[] = []; edges: GEdge[] = []; byId: Record<string, GNode> = {}; edgeBy: Record<string, GEdge> = {};
  view: View = { x: 0, y: 0, k: 1 };
  autoFit = true; marks: Marks = {}; focus: Focus | null = null; hover: Hover = null;
  layoutDone: Promise<void> = Promise.resolve();
  private sim = 0; private tween = 0; private layoutRes: (() => void) | null = null;
  private pos: Record<string, [number, number]> = {};
  private drag: { x: number; y: number } | null = null; private nodeDrag: GNode | null = null;
  private gE: Element; private gN: Element; private vp: Element;
  private off: (() => void)[] = [];

  constructor(private svg: SVGSVGElement, private cb: Callbacks) {
    this.gE = svg.querySelector('.g-edges')!; this.gN = svg.querySelector('.g-nodes')!; this.vp = svg.querySelector('.g-viewport')!;
    const on = <T extends EventTarget>(t: T, ev: string, fn: (e: any) => void, opt?: AddEventListenerOptions) => { t.addEventListener(ev, fn, opt); this.off.push(() => t.removeEventListener(ev, fn)); };
    on(svg, 'mousedown', (e: MouseEvent) => { this.drag = { x: e.clientX - this.view.x, y: e.clientY - this.view.y }; this.setHover(null); });
    on(window, 'mouseup', () => {
      this.drag = null;
      if (this.nodeDrag) { const n = this.nodeDrag; this.nodeDrag = null; n.pin = false; svg.classList.remove('moving'); this.layout(0.3, 260, false); }
    });
    on(window, 'mousemove', (e: MouseEvent) => {
      if (this.nodeDrag) {
        const r = svg.getBoundingClientRect(), n = this.nodeDrag;
        n.x = (e.clientX - r.left - this.view.x) / this.view.k; n.y = (e.clientY - r.top - this.view.y) / this.view.k; n.vx = n.vy = 0; return;
      }
      if (this.drag) { this.manual(); this.view.x = e.clientX - this.drag.x; this.view.y = e.clientY - this.drag.y; this.paint(); }
    });
    on(svg, 'wheel', (e: WheelEvent) => {
      e.preventDefault(); this.manual();
      const k = Math.exp(-e.deltaY * 0.001), r = svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      this.view.x = mx - (mx - this.view.x) * k; this.view.y = my - (my - this.view.y) * k; this.view.k *= k; this.paint();
    }, { passive: false });
  }

  destroy() { cancelAnimationFrame(this.sim); cancelAnimationFrame(this.tween); this.off.forEach((f) => f()); this.gE.innerHTML = ''; this.gN.innerHTML = ''; }
  private manual() { this.autoFit = false; this.cb.onManual(); }
  private setHover(h: Hover, e?: MouseEvent) { this.hover = h; this.cb.onHover(h, e?.clientX ?? 0, e?.clientY ?? 0); }
  private get w() { return this.svg.clientWidth; }
  private get h() { return this.svg.clientHeight; }

  /* ---------- data: update in place, so nothing flickers ---------- */
  sync(g: RawGraph, fresh: boolean) {
    const old = fresh ? {} as Record<string, GNode> : this.byId, oldE = fresh ? {} as Record<string, GEdge> : this.edgeBy;
    if (fresh) { this.gE.innerHTML = ''; this.gN.innerHTML = ''; }
    const ids = new Set(g.nodes.map((n) => n.id)), nb: Record<string, string[]> = {};
    g.edges.forEach((e) => { (nb[e.a] ||= []).push(e.b); (nb[e.b] ||= []).push(e.a); });
    let changed = fresh;
    for (const id in old) if (!ids.has(id)) { this.pos[id] = [old[id].x, old[id].y]; old[id].el.remove(); old[id].tx.remove(); changed = true; }
    const keys = new Set(g.edges.map((e) => pair(e.a, e.b)));
    for (const k in oldE) if (!keys.has(k)) { oldE[k].el.remove(); oldE[k].hit.remove(); changed = true; }
    const vals = Object.values(old);
    const mid: [number, number] = vals.length ? [vals.reduce((a, n) => a + n.x, 0) / vals.length, vals.reduce((a, n) => a + n.y, 0) / vals.length] : [0, 0];
    const byId: Record<string, GNode> = {}, edgeBy: Record<string, GEdge> = {};
    g.edges.forEach((e) => { // edges first so they sit under nodes
      const k = pair(e.a, e.b); let o = oldE[k];
      if (!o) {
        changed = true;
        o = { ...e, el: el('line', {}, this.gE) as SVGLineElement, hit: el('line', { stroke: 'transparent', 'stroke-width': 12 }, this.gE) as SVGLineElement };
        o.hit.addEventListener('mouseenter', (ev) => this.setHover({ edge: k }, ev as MouseEvent));
        o.hit.addEventListener('mousemove', (ev) => this.cb.onHover(this.hover, (ev as MouseEvent).clientX, (ev as MouseEvent).clientY));
        o.hit.addEventListener('mouseleave', () => this.setHover(null));
      }
      Object.assign(o, e); edgeBy[k] = o;
      o.el.setAttribute('stroke', e.kind === 'fact' ? '#8E8E93' : e.kind === 'synonym' ? '#CB30E0' : '#C7C7CC');
      o.el.setAttribute('stroke-width', String(e.kind === 'fact' ? 1.8 : 1.1));
      o.el.setAttribute('stroke-dasharray', e.hidden ? '3 4' : e.kind === 'synonym' ? '5 3' : '');
      o.el.setAttribute('opacity', String(e.hidden ? 0.35 : 1));
    });
    g.nodes.forEach((n) => {
      let o = old[n.id];
      if (!o) {
        changed = true;
        const ns = (nb[n.id] || []).map((i) => old[i]).filter(Boolean);
        const cx = ns.length ? ns.reduce((a, q) => a + q.x, 0) / ns.length : mid[0], cy = ns.length ? ns.reduce((a, q) => a + q.y, 0) / ns.length : mid[1];
        const j = ns.length ? 45 : 160, mem = !fresh && this.pos[n.id]; // a node that comes back returns to where it was
        o = { ...n, x: mem ? mem[0] : cx + (Math.random() - 0.5) * j, y: mem ? mem[1] : cy + (Math.random() - 0.5) * j, vx: 0, vy: 0, pr: 0, r: 0, pin: false, born: performance.now(),
          el: el(n.kind === 'chunk' ? 'rect' : 'circle', {}, this.gN) as SVGElement, tx: el('text', { 'pointer-events': 'none' }, this.gN) as SVGTextElement };
        const node = o;
        node.el.addEventListener('mouseenter', (ev) => this.setHover({ node: n.id }, ev as MouseEvent));
        node.el.addEventListener('mousemove', (ev) => this.cb.onHover(this.hover, (ev as MouseEvent).clientX, (ev as MouseEvent).clientY));
        node.el.addEventListener('mouseleave', () => this.setHover(null));
        node.el.addEventListener('mousedown', (ev) => { ev.stopPropagation(); ev.preventDefault(); this.setHover(null); this.manual(); this.nodeDrag = node; node.pin = true; node.vx = node.vy = 0; this.svg.classList.add('moving'); this.layout(0.35, 1e9, false); });
      }
      o.pin = !fresh && (!!old[n.id] || !!this.pos[n.id]); // existing nodes stay put while new ones settle around them
      const { x, y, vx, vy, pr, pin, born, flash } = o, { el: e1, tx } = o;
      Object.assign(o, n, { x, y, vx, vy, pr, pin, born, flash, el: e1, tx });
      o.r = n.kind === 'chunk' ? 8 : 4.5 + Math.min(n.degree || 0, 8) * 0.55;
      o.el.setAttribute('fill', n.kind === 'chunk' ? 'var(--orange)' : 'var(--blue)'); o.el.setAttribute('fill-opacity', String(n.hidden ? 0.18 : 1));
      o.tx.setAttribute('fill', n.kind === 'chunk' ? 'var(--foreground)' : 'var(--muted-foreground)'); o.tx.setAttribute('font-weight', String(n.kind === 'chunk' ? 600 : 400));
      o.tx.setAttribute('font-size', '11'); o.tx.setAttribute('opacity', String(n.hidden ? 0.5 : 1));
      o.tx.textContent = n.label.length > 26 ? n.label.slice(0, 25) + '…' : n.label; byId[n.id] = o;
    });
    Object.values(edgeBy).forEach((e) => { e.s = byId[e.a]; e.t = byId[e.b]; });
    this.byId = byId; this.edgeBy = edgeBy; this.nodes = Object.values(byId); this.edges = Object.values(edgeBy);
    if (fresh) { this.autoFit = true; this.pos = {}; }
    this.ring();
    if (changed) this.layout(fresh ? 1 : 0.15, fresh ? 420 : 260, true); else this.paint();
    this.applyFocus();
  }

  /* ---------- drawing ---------- */
  paint() {
    const now = performance.now(), { view, marks, focus, hover } = this;
    this.nodes.forEach((n) => {
      const fl = Math.max(0, 1 - (now - (n.flash || 0)) / 1400), pop = 1 + 0.9 * Math.max(0, 1 - (now - (n.born || 0)) / 700) + 0.7 * fl * (1 + Math.sin(now / 90));
      const r = n.r * (1 + n.pr * 1.6) * pop, e = n.el;
      if (n.kind === 'chunk') { e.setAttribute('x', String(n.x - r)); e.setAttribute('y', String(n.y - r)); e.setAttribute('width', String(2 * r)); e.setAttribute('height', String(2 * r)); }
      else { e.setAttribute('cx', String(n.x)); e.setAttribute('cy', String(n.y)); e.setAttribute('r', String(r)); }
      const show = n.kind === 'chunk' || view.k >= 0.9 || marks[n.id] || n.degree >= 5 || fl > 0 || (hover && 'node' in hover && hover.node === n.id) || (focus && focus.dim && focus.set.has(n.id) && view.k >= 0.5);
      if (fl > 0) { n.el.setAttribute('stroke', 'var(--foreground)'); n.el.setAttribute('stroke-width', '4'); }
      n.tx.setAttribute('display', show ? '' : 'none'); n.tx.setAttribute('font-size', String(Math.max(10, 11 / Math.min(1, view.k))));
      n.tx.setAttribute('x', String(n.x + r + 4)); n.tx.setAttribute('y', String(n.kind === 'chunk' ? n.y - r - 3 : n.y + 4));
    });
    this.edges.forEach((e) => { if (!e.s || !e.t) return; for (const l of [e.el, e.hit]) { l.setAttribute('x1', String(e.s.x)); l.setAttribute('y1', String(e.s.y)); l.setAttribute('x2', String(e.t.x)); l.setAttribute('y2', String(e.t.y)); } });
    this.vp.setAttribute('transform', `translate(${view.x},${view.y}) scale(${view.k})`);
  }

  /** Ring state comes from the marks, so any step can be replayed. */
  ring() {
    this.nodes.forEach((n) => {
      const m = this.marks[n.id], leak = m && n.hidden;
      n.el.setAttribute('stroke', leak ? 'var(--red)' : m ? m.c : n.hidden ? 'var(--red)' : 'var(--card)');
      n.el.setAttribute('stroke-width', String(leak ? 5 : m ? m.w : n.hidden ? 1.2 : 1.5));
      n.el.setAttribute('stroke-dasharray', n.hidden && !m ? '3 3' : '');
      n.pr = m?.pr || 0;
    });
  }
  setMarks(m: Marks) { this.marks = m; this.ring(); this.paint(); }

  /* ---------- layout ---------- */
  /** Nodes repel at long range, edges are springs, and no two nodes may sit closer than their radii plus a gap. */
  layout(alpha0: number, iters: number, fitView = true) {
    cancelAnimationFrame(this.sim); this.layoutRes?.();
    this.layoutDone = new Promise<void>((r) => (this.layoutRes = r));
    let it = 0; const { gap: GAP, rep: REP, grav: GRAV, chunkGap: CGAP, chunkRep: CREP } = LAYOUT;
    // Crowd-aware spacing: the more crowded two documents are, the further apart they are held.
    const own: Record<string, Set<string>> = {}, shared: Record<string, number> = {};
    this.edges.forEach((e) => {
      if (e.kind !== 'mention' || !e.s || !e.t) return;
      const [c, p] = e.s.kind === 'chunk' ? [e.s, e.t] : [e.t, e.s]; (own[c.id] ||= new Set()).add(p.id);
    });
    const ids = Object.keys(own);
    for (let i = 0; i < ids.length; i++) for (let j = i + 1; j < ids.length; j++) { let n = 0; for (const x of own[ids[i]]) if (own[ids[j]].has(x)) n++; if (n) shared[ids[i] + '|' + ids[j]] = shared[ids[j] + '|' + ids[i]] = n; }
    // A document moves together with the entities only it mentions, so pushing documents apart never strands their entities.
    const members: Record<string, string[]> = {};
    for (const c in own) members[c] = [...own[c]].filter((id) => !ids.some((o) => o !== c && own[o].has(id)));
    const shift = (A: GNode, dx: number, dy: number) => { A.x += dx; A.y += dy; if (A.kind === 'chunk') for (const id of members[A.id] || []) { const m = this.byId[id]; if (m && !m.pin) { m.x += dx; m.y += dy; } } };
    const CR = 200; let crowd: Record<string, number> = {};
    const measure = () => {
      const C = this.nodes.filter((n) => n.kind === 'chunk'), E = this.nodes.filter((n) => n.kind !== 'chunk'); crowd = {};
      C.forEach((c) => { let f = 0; const mine = own[c.id] || new Set(); for (const e of E) { if (mine.has(e.id)) continue; const dx = e.x - c.x, dy = e.y - c.y; if (dx * dx + dy * dy < CR * CR) f++; } crowd[c.id] = f; });
    };
    const gapOf = (A: GNode, B: GNode) => CGAP + Math.min(500, (9 * ((crowd[A.id] || 0) + (crowd[B.id] || 0))) / 2 + 12 * (shared[A.id + '|' + B.id] || 0));
    const SUB = this.nodes.length > 60 ? 4 : 2; // simulation steps per animation frame, so big graphs settle in seconds
    const tick = () => {
      if (it % 5 === 0) measure();
      const a = Math.max(0.04, alpha0 * (1 - it / iters)), N = this.nodes, vmax = 6 + 30 * a;
      for (let i = 0; i < N.length; i++) for (let j = i + 1; j < N.length; j++) {
        const A = N[i], B = N[j]; let dx = A.x - B.x, dy = A.y - B.y, d2 = dx * dx + dy * dy;
        if (d2 < 0.01) { dx = Math.random() - 0.5; dy = Math.random() - 0.5; d2 = 0.5; }
        const cc = A.kind === 'chunk' && B.kind === 'chunk'; if (d2 > (cc ? 1000000 : 640000)) continue;
        const d = Math.sqrt(d2), f = (REP * (cc ? CREP * (1 + ((crowd[A.id] || 0) + (crowd[B.id] || 0)) / 16) : 1) * a) / d2;
        A.vx += (dx / d) * f; A.vy += (dy / d) * f; B.vx -= (dx / d) * f; B.vy -= (dy / d) * f;
      }
      this.edges.forEach((e) => {
        if (!e.s || !e.t) return;
        const [K, REST] = SPRING[e.kind] || SPRING.fact, dx = e.t.x - e.s.x, dy = e.t.y - e.s.y, d = Math.sqrt(dx * dx + dy * dy) + 0.01, f = (d - REST) * K * a;
        e.s.vx += (dx / d) * f; e.s.vy += (dy / d) * f; e.t.vx -= (dx / d) * f; e.t.vy -= (dy / d) * f;
      });
      N.forEach((n) => {
        n.vx -= n.x * GRAV * a; n.vy -= n.y * GRAV * a;
        const v = Math.hypot(n.vx, n.vy); if (v > vmax) { n.vx *= vmax / v; n.vy *= vmax / v; }
        if (n.pin) { n.vx = n.vy = 0; return; }
        n.x += n.vx; n.y += n.vy; n.vx *= 0.6; n.vy *= 0.6;
      });
      // Collision pass: two nodes never end a step closer than their radii plus the gap, so there is always air between them.
      for (let pass = 0; pass < 2; pass++) for (let i = 0; i < N.length; i++) for (let j = i + 1; j < N.length; j++) {
        const A = N[i], B = N[j], dx = B.x - A.x, dy = B.y - A.y, d = Math.hypot(dx, dy) || 0.01, min = A.r + B.r + (A.kind === 'chunk' && B.kind === 'chunk' ? gapOf(A, B) : GAP);
        if (d < min) { if (A.pin && B.pin) continue; const m = (min - d) / (A.pin || B.pin ? 1 : 2), ux = dx / d, uy = dy / d; if (!A.pin) shift(A, -ux * m, -uy * m); if (!B.pin) shift(B, ux * m, uy * m); }
      }
      // Passages are few, so give them extra passes: they are the anchors of each cluster and must stay well apart.
      const C = N.filter((n) => n.kind === 'chunk');
      for (let pass = 0; pass < 8; pass++) for (let i = 0; i < C.length; i++) for (let j = i + 1; j < C.length; j++) {
        const A = C[i], B = C[j], dx = B.x - A.x, dy = B.y - A.y, d = Math.hypot(dx, dy) || 0.01, G = gapOf(A, B);
        if (d < G && !(A.pin && B.pin)) { const m = (G - d) / (A.pin || B.pin ? 1 : 2), ux = dx / d, uy = dy / d; if (!A.pin) shift(A, -ux * m, -uy * m); if (!B.pin) shift(B, ux * m, uy * m); }
      }
      it++;
    };
    const frame = () => {
      for (let i = 0; i < SUB && it < iters; i++) tick();
      if (fitView && this.autoFit && it % 10 < SUB) this.fit();
      this.paint();
      if (it < iters) this.sim = requestAnimationFrame(frame);
      else { this.nodes.forEach((n) => (n.pin = false)); if (fitView && this.autoFit) this.fit(); this.paint(); this.layoutRes?.(); }
    };
    frame();
  }

  /* ---------- view ---------- */
  fit() {
    const all = this.nodes, N = this.focus && this.focus.auto ? all.filter((n) => this.focus!.set.has(n.id)) : all;
    if (!N.length) return;
    const w = this.w, h = this.h, xs = N.map((n) => n.x), ys = N.map((n) => n.y);
    const x0 = Math.min(...xs) - 60, x1 = Math.max(...xs) + 120, y0 = Math.min(...ys) - 30, y1 = Math.max(...ys) + 30;
    const k = Math.max(0.04, Math.min(1.3, Math.min(w / Math.max(80, x1 - x0), h / Math.max(80, y1 - y0))));
    this.view = { k, x: w / 2 - (k * (x0 + x1)) / 2, y: h / 2 - (k * (y0 + y1)) / 2 };
  }
  /** Follow the content again after a manual zoom or pan. */
  refit() { this.autoFit = true; this.fit(); this.paint(); }
  zoomBy(f: number) { this.manual(); const w = this.w / 2, h = this.h / 2, v = this.view; v.x = w - (w - v.x) * f; v.y = h - (h - v.y) * f; v.k *= f; this.paint(); }
  resize() { if (this.autoFit) this.fit(); this.paint(); }

  flyTo(nodes: GNode[], opts: { noPulse?: boolean } = {}) {
    if (!nodes.length) return;
    this.manual(); cancelAnimationFrame(this.tween);
    const w = this.w, h = this.h, xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const k = nodes.length === 1 ? Math.max(this.view.k, 1.6) : Math.max(0.05, Math.min(2.2, 0.8 * Math.min(w / Math.max(120, x1 - x0 + 160), h / Math.max(120, y1 - y0 + 120))));
    const from = { ...this.view }, to = { k, x: w / 2 - k * cx, y: h / 2 - k * cy }, t0 = performance.now(), now = t0;
    if (!opts.noPulse) nodes.forEach((n) => (n.flash = now));
    const f = (t: number) => {
      const u = Math.min(1, (t - t0) / 520), e = 1 - Math.pow(1 - u, 3);
      this.view = { k: from.k + (to.k - from.k) * e, x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e }; this.paint();
      if (u < 1 || performance.now() - now < 1400) this.tween = requestAnimationFrame(f); else { this.ring(); this.paint(); }
    };
    f(t0);
  }

  /* ---------- focus: hide everything but a set of nodes ---------- */
  setFocus(f: Focus | null) { this.focus = f; this.applyFocus(); }
  applyFocus() {
    const f = this.focus, on = !!(f && f.dim), keep = (n: GNode) => !on || f!.set.has(n.id);
    this.nodes.forEach((n) => { const k = keep(n); (n.el as SVGElement).style.display = k ? '' : 'none'; n.tx.style.display = k ? '' : 'none'; });
    this.edges.forEach((e) => { const k = !on || (f!.set.has(e.a) && f!.set.has(e.b)); e.el.style.display = k ? '' : 'none'; e.hit.style.display = k ? '' : 'none'; });
    this.paint();
  }

  /** Nodes named by ids, or by label (exact, or the start of a passage title). */
  find(ids: string[] = [], labels: string[] = []): GNode[] {
    const out = new Set<GNode>();
    ids.forEach((i) => this.byId[i] && out.add(this.byId[i]));
    labels.forEach((l) => {
      const k = l.trim().toLowerCase();
      this.nodes.filter((n) => n.label.toLowerCase() === k || (n.label.toLowerCase().startsWith(k) && k.length > 3 && n.kind === 'chunk')).slice(0, 2).forEach((n) => out.add(n));
    });
    return [...out];
  }
}
