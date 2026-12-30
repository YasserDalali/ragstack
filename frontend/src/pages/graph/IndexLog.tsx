import { useEffect, useRef } from 'react';
import { ms, usd } from '@/lib/format';
import type { IndexState } from '@/lib/types';
import { Empty, Card, Kpi } from '@/ui';

export type Entry =
  | { kind: 'start'; d: any } | { kind: 'users'; users: string[] } | { kind: 'skip'; title: string; acl: string }
  | { kind: 'doc'; title: string; acl: string; text: string; ner?: { ms: number; entities: string[] }; triples?: { ms: number; items: string[][] }; embedded?: { ms: number; facts: number; phrases: number }; ms?: number }
  | { kind: 'summary'; d: any } | { kind: 'error'; message: string };

const Head = ({ a, b }: { a: React.ReactNode; b?: React.ReactNode }) => <h4><span>{a}</span><span>{b}</span></h4>;

/** The indexing tab: a live log while indexing runs, and before that, what this user can see of the index. */
export function IndexTab({ log, state, user, readable, ghosts, locate }: {
  log: Entry[]; state: IndexState | null; user: string; readable: (acl: string) => boolean; ghosts: boolean; locate: (labels: string[]) => void;
}) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { if (log.length) end.current?.scrollIntoView({ block: 'end' }); }, [log.length]);
  const show = (acl: string) => readable(acl) || ghosts;
  if (!log.length) {
    const ds = (state?.docs ?? []).filter((d) => d.graph && show(d.acl)), facts = ds.reduce((a, d) => a + d.facts, 0);
    if (!ds.length) return <Empty icon="database">Press <b>Index</b> to watch OpenIE, embedding and synonym linking run.</Empty>;
    return <>
      <Card className="log-card"><Head a={<>What <b>{user}</b> can see of the index</>} />
        <div className="note">{ds.length} of {state!.documents} documents, {facts} facts. Press Index to watch indexing run live.</div></Card>
      {ds.map((d) => <Card key={d.name} className="log-card"><div role="button" tabIndex={0} className="link" onClick={() => locate([d.title || d.name])}>
        <Head a={d.title || d.name} b={`${d.facts} facts`} /><div className="note">who can read it: <b>{d.acl}</b></div></div></Card>)}
    </>;
  }
  return <>
    {log.map((e, i) => {
      if (e.kind === 'start') return <Card key={i} className="log-card"><Head a="Start" b={ms(e.d.t_ms)} /><div className="note">{e.d.docs} documents to index. Already indexed ones are skipped.</div></Card>;
      if (e.kind === 'users') return <Card key={i} className="log-card"><Head a="Users" /><div className="note">{e.users.join(', ')} registered with their groups.</div></Card>;
      if (e.kind === 'error') return <Card key={i} className="log-card"><div className="bad">{e.message}</div></Card>;
      if (e.kind === 'skip') return show(e.acl) ? <Card key={i} className="log-card"><Head a={e.title} b="skipped" /><div className="note">already indexed</div></Card> : null;
      if (e.kind === 'summary') return (
        <Card key={i} className="log-card"><Head a="Indexed" b={ms(e.d.t_ms)} />
          <div className="kpis"><Kpi value={e.d.llm_calls} label="LLM calls" /><Kpi value={e.d.tokens_in + e.d.tokens_out} label="tokens" /><Kpi value={usd(e.d.cost_usd)} label="LLM cost" /></div>
          <div className="note">{e.d.state.facts} facts, {e.d.state.phrases} phrases, {e.d.state.synonyms} synonym edges. Now ask a question.</div></Card>);
      if (!show(e.acl)) return null;
      return (
        <Card key={i} className="log-card"><Head a={e.title} b={e.ms != null ? ms(e.ms) : undefined} />
          <div className="note">{e.text}</div><div className="note">who can read it: <b>{e.acl}</b></div>
          {e.ner && <><div className="note">OpenIE call 1, named entities <b>{ms(e.ner.ms)}</b></div>
            <div className="chips-row">{e.ner.entities.map((x) => <span key={x} role="button" tabIndex={0} className="chip-tag act" onClick={() => locate([x])}>{x}</span>)}{!e.ner.entities.length && <span className="note">none</span>}</div></>}
          {e.triples && <><div className="note">OpenIE call 2, triples <b>{ms(e.triples.ms)}</b></div>
            {e.triples.items.map((x, j) => <div key={j} role="button" tabIndex={0} className="fact act" onClick={() => locate([x[0], x[2]])}><b>{x[0]}</b> {x[1]} <b>{x[2]}</b></div>)}</>}
          {e.embedded && <div className="note">embedded {e.embedded.facts} facts and {e.embedded.phrases} entities <b>{ms(e.embedded.ms)}</b></div>}
        </Card>
      );
    })}
    <div ref={end} />
  </>;
}
