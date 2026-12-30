import { useState } from 'react';
import { stream, withProject } from '@/lib/api';
import { ms, score } from '@/lib/format';
import type { Ev, IndexState } from '@/lib/types';
import { Empty, Badge, Bar, Button, Card, Dialog, useToast } from '@/ui';
import { AnswerView, AuditView, MetricsView, Pending, RankedRow, Rows, StepSection, Venn, WithheldNote } from '@/features/lab';
import type { MapNode } from './HybridMap';
import { COLOR, ICON, STEPS, type Run, type StepKey } from './model';

/* ---------- a project that is not indexed yet, or only in part ---------- */
export function IndexGate({ state, onDone }: { state: IndexState; onDone: () => Promise<void> }) {
  const toast = useToast();
  const pending = state.docs.length - state.docs.filter((d) => d.indexed).length;
  const [going, setGoing] = useState(false); const [done, setDone] = useState(0); const [total, setTotal] = useState(1);
  const go = async () => {
    setGoing(true); setDone(0); let n = 0, failed = '';
    await stream(withProject('/api/index', { graph: false }), {
      start: (d) => setTotal(Math.max(1, d.docs)), doc_done: () => setDone(++n), doc_skip: () => setDone(++n),
      error: (d) => { failed = d.message; },
    }).done;
    setGoing(false);
    try { await onDone(); toast(failed || 'Indexed'); } catch (e) { toast((e as Error).message); }
  };
  const label = going ? 'Indexing' : `Index ${pending} document${pending === 1 ? '' : 's'}`;
  if (state.chunks) return <Button small tone="secondary" busy={going} onClick={go} title="These documents are not in the search yet">{label}</Button>;
  return (
    <div className="stage-empty"><Card glass>
      <div style={{ fontSize: 19, fontWeight: 600 }}>Index this project</div>
      <p className="muted sm">{pending} documents are not indexed yet. Hybrid indexing embeds each one and stores it. It needs no LLM and takes seconds.</p>
      {going && <Bar value={done} max={total} color="var(--primary)" />}
      <Button busy={going} onClick={go}>{label}</Button>
    </Card></div>
  );
}

/* ---------- results tabs ---------- */
export function Steps({ ev, step, sel, title, onSelect, onOpen, onAnswer }: { ev: Ev; step: StepKey; sel: string | null; title: (s: string) => string; onSelect: (k: StepKey) => void; onOpen: (id: string) => void; onAnswer: () => void }) {
  const dense: any[] = ev.dense?.hits ?? [], sparse: any[] = ev.sparse?.hits ?? [];
  const dset = new Set(dense.map((h) => h.chunk)), kset = new Set(sparse.map((h) => h.chunk));
  const sec = (k: StepKey, name: string, sub: string, body?: React.ReactNode) => (
    <StepSection key={k} id={k} title={name} sub={sub} ms={ev[k]?.dt_ms} icon={ICON[k]} color={COLOR[k]} active={step === k} onSelect={() => onSelect(k)}>{body}</StepSection>
  );
  const ranked = (list: any[], color: string, other: Set<string>) => {
    const max = Math.max(...list.map((h) => h.score), 0);
    return <Rows>{list.map((h, i) => <RankedRow key={h.chunk} rank={h.rank ?? i + 1} title={title(h.source)} score={score(h.score)} selected={sel === h.chunk}
      tag={other.has(h.chunk) ? { label: 'both', title: 'Also found by the other search' } : undefined} bar={<Bar value={h.score} max={max} color={color} />} onClick={() => onOpen(h.chunk)} />)}</Rows>;
  };
  const out: React.ReactNode[] = [];
  if (ev.embed) out.push(sec('embed', 'Embed the question', `${ev.embed.dim} numbers, placed on the map as the red star`));
  if (ev.sparse) out.push(sec('sparse', 'Keyword search', "BM25 ranks documents that share the question's words", ranked(sparse, COLOR.sparse, dset)));
  if (ev.dense) out.push(sec('dense', 'Dense search', 'Nearest documents by meaning, scored by cosine similarity', ranked(dense, COLOR.dense, kset)));
  if (ev.fuse) {
    const k = ev.fuse.k, both = [...dset].filter((x) => kset.has(x)).length, d = dset.size - both, w = kset.size - both;
    const top: any[] = ev.fuse.chunks.slice(0, 10), max = Math.max(...top.map((h) => h.rrf), 0), part = (r?: number) => (r ? 1 / (k + r) : 0);
    out.push(sec('fuse', 'Fusion', `Reciprocal rank fusion adds 1 / (${k} + rank) from each list`, <>
      <Venn parts={[{ label: 'keyword only', n: w, color: COLOR.sparse }, { label: 'found by both', n: both, color: COLOR.fuse }, { label: 'dense only', n: d, color: COLOR.dense }]} />
      <Rows>{top.map((h, i) => (
        <RankedRow key={h.chunk} rank={i + 1} title={title(h.source)} score={h.rrf.toFixed(4)} selected={sel === h.chunk} onClick={() => onOpen(h.chunk)}
          bar={<Bar title="Share of the fused score from each list" parts={[{ pct: (part(h.sparse_rank) / max) * 100, color: COLOR.sparse }, { pct: (part(h.dense_rank) / max) * 100, color: COLOR.dense }]} />}
          footer={<div className="ranks"><span style={{ color: COLOR.sparse }}>K {h.sparse_rank ?? '–'}</span><span style={{ color: COLOR.dense }}>D {h.dense_rank ?? '–'}</span></div>} />))}</Rows>
    </>));
  }
  if (ev.rerank?.enabled) {
    const t: any[] = ev.rerank.chunks.slice(0, 10), m = Math.max(...t.map((h) => h.rerank ?? 0), 0);
    out.push(sec('rerank', 'Rerank', 'A second model re-reads the best candidates', <Rows>{t.map((h, i) => <RankedRow key={h.chunk} rank={i + 1} title={title(h.source)} score={score(h.rerank)} bar={<Bar value={h.rerank ?? 0} max={m} color={COLOR.rerank} />} onClick={() => onOpen(h.chunk)} />)}</Rows>));
  }
  if (ev.result) {
    const c = ev.compare;
    out.push(sec('result', 'Sent to the model', `The ${ev.result.chunks.length} passages it may read to answer`, <>
      <Rows>{ev.result.chunks.map((h: any, i: number) => <RankedRow key={h.chunk} rank={i + 1} title={title(h.source)} score={`rrf ${h.rrf}`} text={h.text} selected={sel === h.chunk} onClick={() => onOpen(h.chunk)} />)}</Rows>
      {c && <WithheldNote same={c.same_as_all} total={c.oracle?.length ?? 0} withheld={(c.withheld ?? []).map((x: any) => ({ rank: x.rank, label: title(x.source) }))} />}
      <Button tone="ghost" small icon="chevron-right" style={{ marginTop: 10 }} onClick={onAnswer}>Read the answer</Button>
    </>));
  }
  return <>{out}</>;
}

export function Answer({ ev, title }: { ev: Ev; title: (s: string) => string }) {
  const a = ev.answer;
  if (!a) return ev.done ? <Empty>Answer was off for this run.</Empty> : <Pending>Writing...</Pending>;
  const s = ev.summary;
  return <AnswerView text={a.text} refused={a.refused} reason={a.reason} citations={a.citations.map((c: any) => ({ index: c.index, label: title(c.source) }))}
    footer={s && `${(s.total_ms / 1000).toFixed(1)} s · ${s.llm_calls} LLM calls · ${s.tokens_in + s.tokens_out} tokens`} />;
}

export function Audit({ ev, user }: { ev: Ev; user: string }) {
  const a = ev.audit;
  if (!a) return <Pending>Checking...</Pending>;
  return <AuditView leaks={a.leaks} checks={a.checks} summary={<>{user} may not read {a.hidden_documents} documents. Every step is checked against that list, which comes from a separate query.</>} />;
}

export function Metrics({ ev, runs, user }: { ev: Ev; runs: Record<string, Run>; user: string }) {
  const s = ev.summary;
  if (!s) return <Empty>Per-step time, tokens and a run history appear after you ask.</Empty>;
  const times = STEPS.filter(([k]) => ev[k]?.dt_ms != null).map(([k, label]) => ({ label, ms: ev[k].dt_ms as number, llm: false }));
  return <MetricsView heading={<>Last question, as {user}</>}
    kpis={[{ value: ms(s.total_ms), label: 'retrieval time' }, { value: s.llm_calls, label: 'LLM calls' }, { value: s.tokens_in + s.tokens_out, label: 'tokens' }]}
    note="Time per step:" times={times}
    history={{ head: ['user', 'time', 'calls', 'leaks', 'withheld', 'answer'], rows: Object.values(runs).filter((r) => r.ev.summary).map((r) => [
      r.user, ms(r.ev.summary.total_ms), r.ev.summary.llm_calls, <span className={r.ev.audit?.leaks ? 'bad' : 'ok'}>{r.ev.audit?.leaks ?? ''}</span>, r.ev.compare?.withheld?.length ?? '',
      r.ev.answer ? (r.ev.answer.refused ? <span className="bad">declined</span> : 'answered') : '']) }} />;
}

/* ---------- one chunk, in full ---------- */
export function ChunkDialog({ node, colors, info, onClose, onAccess }: { node?: MapNode; colors: Record<string, string>; info: any; onClose: () => void; onAccess: () => void }) {
  const rows = info ? [info.result > 0 && ['Final result', '#' + info.result], info.dense && ['Dense (meaning)', `#${info.dense.rank} · ${score(info.dense.score)}`],
    info.sparse && ['Keyword (BM25)', `#${info.sparse.rank} · ${score(info.sparse.score)}`], info.fused && ['Fused (RRF)', score(info.fused.rrf)],
    info.fused?.rerank != null && ['Rerank', score(info.fused.rerank)]].filter(Boolean) as string[][] : [];
  return (
    <Dialog open={!!node} onClose={onClose} title={node?.label ?? ''} wide footer={<Button tone="secondary" onClick={onClose}>Close</Button>}>
      {node && <>
        <div className="badges">
          <span className="badge" style={{ background: (colors[node.acl] ?? '#8E8E93') + '22' }}>{node.acl || 'no access rule'}</span>
          <Badge>{node.source}</Badge><Badge>chunk {node.index + 1}</Badge><Badge>{node.tokens} tokens</Badge>
          <Button tone="ghost" small style={{ marginLeft: 'auto' }} onClick={onAccess}>Access and delete</Button>
        </div>
        <div className="chunk-full">{node.text}</div>
        {rows.length ? <><h4 className="eyebrow">In the last question</h4><table className="kv"><tbody>{rows.map(([k, v]) => <tr key={k}><td>{k}</td><td>{v}</td></tr>)}</tbody></table></>
          : <p className="sm muted">Ask a question to see where this chunk ranks.</p>}
      </>}
    </Dialog>
  );
}
