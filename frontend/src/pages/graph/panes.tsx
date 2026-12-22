import { ms, usd } from '@/lib/format';
import type { Ev } from '@/lib/types';
import { Empty, Bar, Button } from '@/ui';
import { AnswerView, AuditView, MetricsView, Pending, RankedRow, Rows, StepSection, WithheldNote } from '@/features/lab';
import { COLOR, ICON, LLM_STEPS, SUB, type GRun } from './steps';

export type Tab = 'index' | 'steps' | 'answer' | 'metrics' | 'audit';

const Fact = ({ f, kept, onClick }: { f: Ev; kept?: boolean; onClick: () => void }) => (
  <div role="button" tabIndex={0} className={'fact act' + (kept ? ' kept' : '')} title="Click to find these nodes in the graph" onClick={onClick}
    onKeyDown={(e) => { if (e.key === 'Enter') onClick(); }}><b>{f.s}</b> {f.p} <b>{f.o}</b> <span className="sc">({f.score.toFixed(2)})</span></div>
);

export type Loc = (ids?: string[], labels?: string[]) => void;

export function Steps({ run, focusKey, T, nm, locate, onFocus, onTab }: { run: GRun; focusKey: string; T: (n: string) => string; nm: (id: string) => string; locate: Loc; onFocus: (k: string) => void; onTab: (t: Tab) => void }) {
  const sec = (k: string, title: string, body: React.ReactNode, d?: Ev, sub = SUB[k]) => (
    <StepSection key={k} id={k} title={title} sub={sub} ms={d?.dt_ms} icon={ICON[k]} color={COLOR[k]} active={focusKey === k} onSelect={() => onFocus(k)}>{body}</StepSection>
  );
  const ranked = (rows: [string, number][], color: string, digits = 3) => {
    const max = Math.max(...rows.map((r) => r[1]), 1e-9);
    return <Rows empty="No hits.">{rows.map(([id, v], i) => <RankedRow key={id} rank={i + 1} title={nm(id)} score={v.toFixed(digits)} bar={<Bar value={v} max={max} color={color} />} onClick={() => locate([id])} hint="Click to find it in the graph" />)}</Rows>;
  };
  const out: React.ReactNode[] = [];
  if (run.start) out.push(sec('query', 'Question', <><p>{run.start.question}</p><div className="note">asked as <b>{run.start.user}</b>{run.start.groups.length ? ' (groups: ' + run.start.groups.join(', ') + ')' : ' (no groups)'}. Every read below is limited to what this user can see.</div></>, run.events.find((e) => e[0] === 'query')?.[1]));
  for (const [k, d] of run.events) {
    if (k === 'query') continue;
    if (k === 'dense') out.push(sec(k, 'Dense search', ranked(d.hits.slice(0, 6).map((h: Ev) => [h.chunk, h.score || 0]), COLOR.dense), d));
    else if (k === 'facts') out.push(sec(k, 'Query to fact match', d.candidates.length ? d.candidates.map((f: Ev, i: number) => <Fact key={i} f={f} onClick={() => locate([f.s_id, f.o_id])} />) : <div className="note">no visible facts</div>, d));
    else if (k === 'filter') out.push(sec(k, 'LLM recognition filter', <>{d.kept.length ? d.kept.map((f: Ev, i: number) => <Fact key={i} f={f} kept onClick={() => locate([f.s_id, f.o_id])} />) : <div className="bad">no fact survived</div>}<div className="note">{d.tokens_in || 0} tokens in, {d.tokens_out || 0} out</div></>, d));
    else if (k === 'fallback') out.push(sec(k, 'Fallback', <div className="bad">{d.reason}</div>, d));
    else if (k === 'subgraph') out.push(sec(k, 'Subgraph loaded', <div className="note">{d.phrases.length} entities, {d.chunks.length} documents, {d.edges} relationships. This is the user's whole visible graph, loaded fresh for the query. Nothing outside it can be reached. The graph view narrows to what the query used.</div>, d));
    else if (k === 'seeds') out.push(sec(k, 'PageRank seeds', ranked((Object.entries(d.weights) as [string, number][]).sort((x, y) => y[1] - x[1]).slice(0, 8), COLOR.seeds), d, "Where the walk starts. Bar length is each seed's weight, relative to the heaviest."));
    else if (k === 'ppr') out.push(sec(k, 'Personalized PageRank', ranked((Object.entries(d.scores) as [string, number][]).sort((x, y) => y[1] - x[1]).slice(0, 8), COLOR.ppr), d, `${d.nodes} nodes, ${d.edges} relationships walked. Top mass, relative to the highest.`));
    else if (k === 'result') {
      const rows: Ev[] = d.chunks.slice(0, 8), max = Math.max(...rows.map((c) => c.score), 1e-9), c = run.compare;
      out.push(sec(k, 'Ranked documents', <>
        <Rows>{rows.map((r) => <RankedRow key={r.chunk} rank={r.rank} title={T(r.source)} score={r.score.toFixed(4)} bar={<Bar value={r.score} max={max} color="var(--red)" />} text={r.text} onClick={() => locate([r.chunk])} hint="Click to find it in the graph" />)}</Rows>
        {c && <WithheldNote same={c.same_as_all} total={c.oracle?.length ?? 0} withheld={(c.withheld ?? []).map((x: Ev) => ({ rank: x.rank, label: T(x.source), onClick: () => locate([x.chunk]) }))} />}
      </>, d));
    }
    else if (k === 'grade') out.push(sec(k, 'Evidence grade', <><div>score <b>{d.score}</b></div><div className="note">{d.reason}</div></>, d));
    else if (k === 'answer') out.push(sec(k, 'Answer', <Button tone="ghost" small icon="chevron-right" onClick={() => onTab('answer')}>Read the answer</Button>, d));
    else if (k === 'audit') out.push(sec(k, 'Access check', <Button tone="ghost" small icon="chevron-right" onClick={() => onTab('audit')}>{d.leaks ? `${d.leaks} leaked. See the audit` : 'No leaks. See the audit'}</Button>, d));
  }
  if (run.error) out.push(sec('error', 'Error', <div className="bad">{run.error}</div>, undefined, undefined));
  return <>{out}</>;
}

export function Answer({ run, T, locate }: { run: GRun; T: (n: string) => string; locate: Loc }) {
  const d = run.events.find((e) => e[0] === 'answer')?.[1], res = run.events.find((e) => e[0] === 'result')?.[1];
  if (!d) return run.done ? <Empty>Answer was off for this run.</Empty> : <Pending>Writing...</Pending>;
  const s = run.summary, src = (id: string) => { const r = res?.chunks.find((c: Ev) => c.chunk === id); return r ? T(r.source) : id.slice(0, 8); };
  return <AnswerView text={d.text} refused={d.refused} reason={d.reason}
    citations={d.citations.map((c: Ev) => ({ index: c.index, label: T(c.source), onClick: () => locate([c.chunk_id]) }))}
    evidence={d.evidence.map((id: string) => ({ label: src(id), onClick: () => locate([id]) }))}
    footer={s && `${(s.total_ms / 1000).toFixed(1)} s · ${s.llm_calls} LLM calls · ${s.tokens_in + s.tokens_out} tokens`} />;
}

export function Audit({ run, T, locate }: { run: GRun; T: (n: string) => string; locate: Loc }) {
  const a = run.audit; if (!a) return <Pending>Checking...</Pending>;
  return <AuditView leaks={a.leaks} checks={a.checks} onLeak={(x) => locate([], [T(x)])}
    summary={<>{run.user} may not read {a.hidden_passages} documents and {a.hidden_phrases} entities. Each step's output is checked against that forbidden set, which comes from an inverse ACL query, a different SQL path from the retrieval filter.</>} />;
}

export function Metrics({ run, history, indexRun }: { run?: GRun; history: GRun[]; indexRun: Ev | null }) {
  const sm = run?.summary;
  if (!sm && !indexRun && !history.length) return <Empty icon="scatter">Per-step time, tokens, cost and a run history appear after you ask.</Empty>;
  return <>
    {indexRun && <MetricsView heading="Last indexing run" kpis={[{ value: ms(indexRun.t_ms), label: 'time' }, { value: indexRun.llm_calls, label: 'LLM calls' }, { value: usd(indexRun.cost_usd), label: 'cost' }]} />}
    {sm && <MetricsView heading={<>Last question, as {run!.user}</>} kpis={[{ value: ms(sm.total_ms), label: 'retrieval time' }, { value: sm.llm_calls, label: 'LLM calls' }, { value: usd(sm.cost_usd), label: 'cost' }]}
      note={<>{sm.tokens_in} tokens in, {sm.tokens_out} out{sm.fell_back && <> · <span className="bad">fell back to dense</span></>}. Time per step (<span style={{ color: 'var(--purple-ink)' }}>purple</span> waits on the LLM):</>}
      times={Object.entries(sm.steps as Record<string, number>).map(([k, v]) => ({ label: k, ms: v, llm: LLM_STEPS.has(k) }))} />}
    <MetricsView kpis={[]} history={{ head: ['user', 'time', 'calls', 'cost', 'leaks', 'withheld', 'answer'], rows: history.map((r) => [
      r.user, ms(r.summary?.total_ms), r.summary?.llm_calls ?? '', usd(r.summary?.cost_usd), <span className={r.audit?.leaks ? 'bad' : 'ok'}>{r.audit?.leaks ?? ''}</span>, r.compare?.withheld.length ?? '',
      (() => { const x = r.events.find((e) => e[0] === 'answer'); return x ? (x[1].refused ? <span className="bad">refused</span> : 'answered') : ''; })()]) }} />
  </>;
}
