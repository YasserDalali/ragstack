import type { GraphEngine, Hover } from '@/lib/graph/engine';
import { HoverCard, HoverKind } from '@/features/lab';

const ROLE: Record<string, string> = { 'var(--yellow)': 'candidate fact', 'var(--green)': 'kept by the filter', 'var(--purple)': 'PageRank seed', 'var(--red)': 'returned document' };
const List = ({ title, items }: { title: string; items: string[] }) => items.length ? <><HoverKind>{title}</HoverKind>{items.map((f, i) => <div className="sub" key={i}>{f}</div>)}</> : null;

/** What the pointer is over: a passage, an entity, or a link between two nodes. */
export function GraphHover({ hover, at, engine, user, aclByTitle }: { hover: Hover; at: { x: number; y: number }; engine: GraphEngine; user: string; aclByTitle: Record<string, string> }) {
  if (!hover) return null;
  const hidden = (what: boolean) => what ? <div className="err">Hidden from {user}. If a step touches it, that is a leak.</div> : null;
  const role = (id: string) => { const m = engine.marks[id]; if (!m) return null;
    return <>{ROLE[m.c] && <div className="meta"><span style={{ color: m.c }}>●</span> {ROLE[m.c]}</div>}{m.pr ? <div className="meta">PageRank mass {((m.pr / 0.9) * 100).toFixed(0)}% of the top node</div> : null}</>; };
  let body: React.ReactNode = null;
  if ('node' in hover) {
    const n = engine.byId[hover.node]; if (!n) return null;
    body = n.kind === 'chunk'
      ? <><HoverKind>document</HoverKind><h5>{n.label}</h5><div className="meta">who can read it: <b>{aclByTitle[n.label] ?? '?'}</b> · {n.degree} entities linked</div>
          <div className="tx">{n.text}</div><List title="facts extracted from it" items={n.facts} />{role(n.id)}{hidden(!!n.hidden)}</>
      : <><HoverKind>entity</HoverKind><h5>{n.label}</h5><div className="meta">{n.degree} connections · in {n.passages.length} document{n.passages.length === 1 ? '' : 's'}</div>
          <List title="mentioned in" items={n.passages} /><List title="facts" items={n.facts} />{role(n.id)}{hidden(!!n.hidden)}</>;
  } else {
    const e = engine.edgeBy[hover.edge], A = e && engine.byId[e.a], B = e && engine.byId[e.b]; if (!e || !A || !B) return null;
    const ends = <div className="meta"><b>{A.label}</b> ↔ <b>{B.label}</b></div>, hid = e.hidden ? <div className="err">Hidden from {user}</div> : null;
    if (e.kind === 'fact') body = <><HoverKind>fact link</HoverKind>{ends}{(e.facts ?? []).map((f, i) => <div className="sub" key={i}><b>{f.fact}</b><div className="meta">from {f.from}</div></div>)}{hid}</>;
    else if (e.kind === 'synonym') body = <><HoverKind>synonym link</HoverKind>{ends}<div className="sub">Near-synonym entities, cosine similarity <b>{e.score}</b>. This relationship lets PageRank hop between two spellings of one thing.</div>{hid}</>;
    else { const [p, c] = A.kind === 'chunk' ? [B, A] : [A, B];
      body = <><HoverKind>mention link</HoverKind><div className="sub"><b>{p.label}</b> is mentioned in the document <b>{c.label}</b>. It lets PageRank move between an entity and its documents.</div>{hid}</>; }
  }
  return <HoverCard x={at.x} y={at.y}>{body}</HoverCard>;
}
