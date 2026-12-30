import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useProjectTitle } from '@/lib/useProjectTitle';
import { json, post, stream, withProject } from '@/lib/api';
import type { GraphEngine, Hover } from '@/lib/graph/engine';
import type { Ev, IndexState, Question, Sample } from '@/lib/types';
import { useLock } from '@/lib/useLock';
import { Empty, Group, GroupButton, GroupToggle, PanelLayout, Switch, usePanels, useToast, type SegItem } from '@/ui';
import { DocDialog } from '@/features/people';
import { AskCard, CORPUS_PANEL, Float, LabHeader, Legend, ResultsPanel, SIDE_PANEL, STAGE_PANEL, ScopeBar, Stage, StageNote, Stepper, ZoomControls, type StepChip } from '@/features/lab';
import { CorpusPanel } from './Corpus';
import { GraphCanvas } from './GraphCanvas';
import { GraphHover } from './GraphHover';
import { IndexTab, type Entry } from './IndexLog';
import { ICON, PIPE, SCOPED, marksFor, usedIds, type GRun } from './steps';
import { Answer, Audit, Metrics, Steps, type Tab } from './panes';

const sleep = (t: number) => new Promise((r) => setTimeout(r, t));


export function GraphPage() {
  const toast = useToast();
  const projectTitle = useProjectTitle('HippoRAG 2');
  const panels = usePanels('/graph', [CORPUS_PANEL, STAGE_PANEL, SIDE_PANEL]);
  const [engine, setEngine] = useState<GraphEngine | null>(null);
  const eng = useRef<GraphEngine | null>(null);
  const onEngine = useCallback((e: GraphEngine | null) => { eng.current = e; setEngine(e); }, []);

  const [sample, setSample] = useState<Sample | null>(null);
  const [state, setState] = useState<IndexState | null>(null);
  const [user, setUser] = useState(''); const [graphUser, setGraphUser] = useState('');
  const [runs, setRuns] = useState<Record<string, GRun>>({});
  const [history, setHistory] = useState<GRun[]>([]);
  const [focusKey, setFocusKey] = useState<string>('query');
  const [tab, setTab] = useState<Tab>('steps');
  const [ghosts, setGhosts] = useState(false);
  const [scopeOff, setScopeOff] = useState(false); const [scope, setScope] = useState<string | null>(null);
  const [manual, setManual] = useState(false);
  const [sel, setSel] = useState<Set<string>>(new Set());
  const [busy, lock] = useLock(); const [replaying, setReplaying] = useState(false);
  const [log, setLog] = useState<Entry[]>([]); const [indexRun, setIndexRun] = useState<Ev | null>(null);
  const [question, setQuestion] = useState(''); const [expect, setExpect] = useState('');
  const [answerOn, setAnswerOn] = useState(true); const [compareOn, setCompareOn] = useState(true);
  const [hov, setHov] = useState<{ h: Hover; x: number; y: number } | null>(null);
  const [info, setInfo] = useState('');
  const [docOpen, setDocOpen] = useState<string | null>(null);
  const userRef = useRef(user); const ghostsRef = useRef(ghosts); const seq = useRef(0);

  const users = sample?.users ?? [];
  const run = runs[graphUser];
  const titleOf = useMemo(() => Object.fromEntries((sample?.docs ?? []).map((d) => [d.name, d.title])), [sample]);
  const T = (n: string) => titleOf[n] || n;
  const aclByTitle = useMemo(() => Object.fromEntries((sample?.docs ?? []).map((d) => [d.title, d.acl])), [sample]);
  const me = users.find((u) => u.id === user);
  /** May the selected user read a document with this access label ("everyone" or "group:g1")? */
  const readable = (a: string) => a.split(', ').some((p) => p === 'everyone' || (!!me && (p === 'user:' + me.id || (p.startsWith('group:') && me.groups.includes(p.slice(6))))));
  const nm = (id: string) => eng.current?.byId[id]?.label ?? id.slice(0, 8);

  /* ---------- the graph and what is drawn on it ---------- */
  const loadGraph = useCallback(async () => {
    const e = eng.current; if (!e) return; const s = ++seq.current;
    const g = await json(withProject('/api/lab-graph', { user: userRef.current, ghosts: ghostsRef.current }));
    if (s !== seq.current) return;  // a newer request is in flight; drop this one
    e.sync(g, !e.nodes.length);
    const vis = e.nodes.filter((n) => !n.hidden).length, hid = e.nodes.length - vis;
    setInfo(`${userRef.current} sees ${vis} nodes` + (hid ? `, ${hid} hidden from them` : '') + (g.truncated ? ' (largest 400 shown)' : ''));
  }, []);

  useEffect(() => {
    if (!engine) return;
    (async () => {
      const s = await json<Sample>(withProject('/api/sample')); setSample(s); setState(s.state);
      const u = (s.users[1] ?? s.users[0])?.id ?? ''; userRef.current = u; setUser(u);
      setSel(new Set(s.state.docs.map((d) => d.acl))); setTab(s.state.facts ? 'steps' : 'index');
      await loadGraph(); setGraphUser(u);
    })().catch((e) => toast(e.message));
  }, [engine]);

  // Ring colours follow the run and the step in focus.
  useEffect(() => { engine?.setMarks(marksFor(run?.events ?? [], focusKey)); }, [engine, run, focusKey, graphUser]);
  // Outside Indexing the graph narrows by itself to what the last query used. "Show all" turns that off until you change tab or ask again.
  useEffect(() => {
    const e = engine; if (!e) return;
    const want = run && graphUser === user && SCOPED.includes(tab) && !scopeOff;
    const ids = want ? usedIds(run.events, e) : new Set<string>(), shown = e.nodes.filter((n) => ids.has(n.id));
    if (!shown.length) { if (e.focus?.auto) { e.setFocus(null); setScope(null); e.autoFit = true; setManual(false); e.fit(); e.paint(); } return; }
    const label = `Only what this query used · ${shown.length} nodes`;
    e.setFocus({ set: ids, dim: true, auto: true, label }); setScope(label); e.flyTo(shown, { noPulse: true });
  }, [engine, run, tab, scopeOff, user, graphUser]);

  const clearScope = useCallback(() => { setScopeOff(true); eng.current?.setFocus(null); setScope(null); }, []);
  useEffect(() => { const k = (e: KeyboardEvent) => { if (e.key === 'Escape') clearScope(); }; document.addEventListener('keydown', k); return () => document.removeEventListener('keydown', k); }, [clearScope]);
  const changeTab = (t: Tab) => { if (t !== tab) setScopeOff(false); setTab(t); };

  /** Click anything that names a node and land on it. A node hidden from this user is shown on demand. */
  const locate = async (ids: string[] = [], labels: string[] = []) => {
    const e = eng.current; if (!e) return;
    let ns = e.find(ids, labels);
    if (!ns.length && !ghostsRef.current) { ghostsRef.current = true; setGhosts(true); await loadGraph(); await e.layoutDone; ns = e.find(ids, labels); }
    if (!ns.length) return toast("That node is not in this user's graph");
    if (e.focus && !ns.every((n) => e.focus!.set.has(n.id))) clearScope();  // the target is outside what the query used: show everything
    e.flyTo(ns);
  };
  const onGhosts = (v: boolean) => { ghostsRef.current = v; setGhosts(v); loadGraph(); };
  const focusStep = (k: string) => { setFocusKey(k); setTimeout(() => document.getElementById('sec-' + k)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }), 0); };
  const selectStep = (k: string) => { focusStep(k); changeTab(k === 'answer' || k === 'audit' ? k : 'steps'); };

  const switchUser = async (u: string) => {
    if (u === userRef.current) return;
    userRef.current = u; setUser(u); ghostsRef.current = false; setGhosts(false); setScopeOff(false); eng.current?.setFocus(null); setScope(null);
    await loadGraph(); setGraphUser(u);
    setFocusKey(runs[u]?.events.some((e) => e[0] === 'result') ? 'result' : 'query');
  };

  /* ---------- asking ---------- */
  const ask = async (u: string) => {
    const q = question.trim(); if (!q) return toast('Type a question first');
    userRef.current = u; setUser(u); ghostsRef.current = false; setGhosts(false); setScopeOff(false); eng.current?.setFocus(null); setScope(null);
    const local: GRun = { user: u, q, events: [] };
    const push = () => setRuns((r) => ({ ...r, [u]: { ...local, events: [...local.events] } }));
    push(); changeTab('steps'); setFocusKey('query');
    await loadGraph(); setGraphUser(u);
    const rec = (k: string) => (d: Ev) => { local.events.push([k, d]); if (k === 'audit') local.audit = d; push(); setFocusKey(k); };
    await stream(withProject('/api/ask', { user: u, q, answer: answerOn, compare: compareOn }), {
      start: (d) => { local.start = d; push(); }, embed: () => {},
      query: rec('query'), dense: rec('dense'), facts: rec('facts'), filter: rec('filter'), subgraph: rec('subgraph'), seeds: rec('seeds'), ppr: rec('ppr'),
      result: rec('result'), grade: rec('grade'), answer: rec('answer'), audit: rec('audit'),
      fallback: (d) => { local.events.push(['fallback', d]); push(); },
      summary: (d) => { local.summary = d; push(); }, compare: (d) => { local.compare = d; push(); },
      error: (d) => { local.error = d.message; push(); },
    }).done;
    local.done = true; push(); setHistory((h) => [...h, { ...local }]); setFocusKey('result');
  };
  const askAll = () => lock(async () => { const start = userRef.current; for (const u of users) await ask(u.id); await switchUser(start); changeTab('metrics'); });
  const replay = async () => {
    if (!run || busy) return; setReplaying(true);
    for (const [k] of PIPE) if (run.events.some((e) => e[0] === k)) { focusStep(k); await sleep(900); }
    setReplaying(false);
  };

  /* ---------- indexing ---------- */
  const doIndex = () => lock(async () => {
    if (!sel.size) return toast('Tick at least one group to index');
    changeTab('index'); setLog([]);
    const entries: Entry[] = []; const flush = () => setLog([...entries]); let cur: Extract<Entry, { kind: 'doc' }> | null = null;
    const base = withProject('/api/index'), url = base + (base.includes('?') ? '&' : '?') + [...sel].map((a) => 'groups=' + encodeURIComponent(a)).join('&');
    await stream(url, {
      start: (d) => { entries.push({ kind: 'start', d }); flush(); },
      users: (d) => { entries.push({ kind: 'users', users: d.users }); flush(); },
      doc_skip: (d) => { entries.push({ kind: 'skip', title: T(d.doc), acl: sample?.docs.find((x) => x.name === d.doc)?.acl ?? 'everyone' }); flush(); },
      doc_start: (d) => { cur = { kind: 'doc', title: T(d.doc), acl: d.acl, text: d.text }; entries.push(cur); flush(); },
      ner: (d) => { if (cur) { cur.ner = { ms: d.dt_ms, entities: d.entities }; flush(); } },
      triples: (d) => { if (cur) { cur.triples = { ms: d.dt_ms, items: d.triples }; flush(); } },
      embedded: (d) => { if (cur) { cur.embedded = { ms: d.dt_ms, facts: d.facts, phrases: d.phrases }; flush(); } },
      doc_done: (d) => { if (cur) { cur.ms = d.dt_ms; flush(); } setState(d.state); loadGraph(); },
      summary: (d) => { setState(d.state); entries.push({ kind: 'summary', d }); flush(); setIndexRun(d); },
      error: (d) => { entries.push({ kind: 'error', message: d.message }); flush(); },
    }).done;
    await loadGraph();
  });
  const doReset = () => lock(async () => {
    try { setState(await post(withProject('/api/reset'))); } catch (e) { return toast((e as Error).message); }
    setRuns({}); setHistory([]); setIndexRun(null); setLog([]); eng.current?.setMarks({}); await loadGraph(); changeTab('index');
  });

  /* ---------- derived: the stepper and the tabs ---------- */
  const doneKeys = new Set(run?.events.map((e) => e[0]));
  const last = Math.max(-1, ...PIPE.map(([k], i) => (doneKeys.has(k) ? i : -1)));
  const nextRun = busy && run && !run.done ? PIPE.find(([k], i) => i > last && !doneKeys.has(k))?.[0] : undefined;
  const chips: StepChip[] = PIPE.map(([k, label]) => ({
    key: k, label, icon: ICON[k],
    status: k === 'audit' && run?.audit?.leaks ? 'bad' : doneKeys.has(k) ? 'done' : k === 'filter' && doneKeys.has('fallback') ? 'bad' : nextRun === k ? 'run' : 'idle',
    ms: run?.events.find((e) => e[0] === k)?.[1].dt_ms,
  }));
  const a = run?.audit;
  const tabs: SegItem<Tab>[] = [
    { key: 'index', label: 'Indexing', icon: 'database' }, { key: 'steps', label: 'Steps', icon: 'layers' }, { key: 'answer', label: 'Answer', icon: 'message-circle' },
    { key: 'metrics', label: 'Metrics', icon: 'scatter' },
    { key: 'audit', label: 'Leak audit', icon: 'shield-check', badge: a ? <b className={a.leaks ? 'no' : 'ok'}>{a.leaks ? '✗ ' + a.leaks : '✓ 0'}</b> : undefined },
  ];
  const progress = state?.docs.length ? (100 * state.docs.filter((d) => d.graph).length) / state.docs.length : 0;

  return (
    <div className="page">
      <LabHeader title={projectTitle} method="graph" users={users} user={user} onUser={switchUser} panels={panels}
        leftPanel={{ id: 'left', label: 'corpus' }} rightPanel={{ id: 'side', label: 'results' }} />
      <PanelLayout panels={panels} onLayout={() => eng.current?.resize()} slots={[
        { id: 'left', node: state && <CorpusPanel state={state} sel={sel} onSel={setSel} readable={readable} ghosts={ghosts} busy={busy} progress={progress} onIndex={doIndex} onReset={doReset} onOpenDoc={setDocOpen} /> },
        { id: 'stage', node: (
          <Stage>
            <GraphCanvas onEngine={onEngine} callbacks={{ onHover: (h, x, y) => setHov(h ? { h, x, y } : null), onManual: () => setManual(true) }} />
            <Float at="tl"><Stepper steps={chips} current={focusKey} onSelect={selectStep} /></Float>
            {scope && <Float at="tl2"><ScopeBar action="Show all" onAction={clearScope}>{scope}</ScopeBar></Float>}
            <Float at="tr" column>
              <Group label="Graph tools">
                <GroupToggle icon="eye" label="Show what this user cannot see" checked={ghosts} onChange={onGhosts} title="Also draw the entities and documents this user may not read, faded with a dashed outline, so you can see what the ACL hides." />
                <GroupButton icon="rotate-ccw" label="Replay" disabled={!run || busy || replaying} onClick={replay} title="Step through the retrieval steps of the last question again." />
              </Group>
              <ZoomControls onIn={() => eng.current?.zoomBy(1.3)} onOut={() => eng.current?.zoomBy(1 / 1.3)} fitDisabled={!manual}
                onFit={() => { setScopeOff(true); eng.current?.setFocus(null); setScope(null); eng.current?.refit(); setManual(false); }} />
            </Float>
            <Legend items={[{ label: 'entity', color: 'var(--blue)' }, { label: 'document', color: 'var(--orange)', shape: 'square' }, { label: 'hidden from this user', color: 'var(--red)', shape: 'dashed' },
              { label: 'candidate fact', color: 'var(--yellow)', shape: 'ring' }, { label: 'kept', color: 'var(--green)', shape: 'ring' }, { label: 'PageRank seed', color: 'var(--purple)', shape: 'ring' },
              { label: 'returned', color: 'var(--red)', shape: 'ring' }, { label: 'size = PageRank mass' }]} />
            <StageNote>{info}</StageNote>
            {hov && engine && <GraphHover hover={hov.h} at={hov} engine={engine} user={user} aclByTitle={aclByTitle} />}
          </Stage>) },
        { id: 'side', node: (
          <div className="side">
            <AskCard question={question} onQuestion={(v) => { setQuestion(v); setExpect(''); }} questions={sample?.questions ?? []} method="graph" expect={expect}
              onPick={(q: Question) => { setQuestion(q.text); setExpect(q.note ?? ''); if (q.as && q.as !== user) switchUser(q.as); }}
              answer={answerOn} onAnswer={setAnswerOn} busy={busy} askLabel={`Ask as ${user}`} onAsk={() => lock(() => ask(user))} onAskAll={askAll}
              extra={<Switch checked={compareOn} onChange={setCompareOn} title="Also run the same question as an unrestricted reader who can see every document, then list which top documents the ACL withheld from you. It never changes your own result.">Show what the ACL withheld</Switch>} />
            <ResultsPanel tabs={tabs} tab={tab} onTab={changeTab}>
              {tab === 'index' ? <IndexTab log={log} state={state} user={user} readable={readable} ghosts={ghosts} locate={(l) => locate([], l)} />
                : tab === 'metrics' ? <Metrics run={run} history={history} indexRun={indexRun} />
                : !run ? <Empty icon="layers">{tab === 'steps' ? <>{user} has not asked anything yet. Press <b>Ask as {user}</b>.</> : tab === 'answer' ? 'The grounded answer and its citations show up here.' : 'After each question, every step is checked for data the user may not see.'}</Empty>
                : tab === 'steps' ? <Steps run={run} focusKey={focusKey} T={T} nm={nm} locate={locate} onFocus={focusStep} onTab={changeTab} />
                : tab === 'answer' ? <Answer run={run} T={T} locate={locate} />
                : <Audit run={run} T={T} locate={locate} />}
            </ResultsPanel>
          </div>) },
      ]} />
      <DocDialog name={docOpen} users={users} onClose={() => setDocOpen(null)} onDeleted={() => location.reload()} />
    </div>
  );
}

