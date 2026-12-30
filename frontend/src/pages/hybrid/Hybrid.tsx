import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useProjectTitle } from '@/lib/useProjectTitle';
import { json, stream, withProject } from '@/lib/api';
import { clip, score } from '@/lib/format';
import type { Ev, IndexState, Question, Sample } from '@/lib/types';
import { Answer, Audit, ChunkDialog, IndexGate, Metrics, Steps } from './panes';
import { ICON, STEPS, type Run, type StepKey, type Tab } from './model';
import { useLock } from '@/lib/useLock';
import { Empty, PanelLayout, usePanels, useToast, type SegItem } from '@/ui';
import { DocDialog } from '@/features/people';
import { STAGE_PANEL, SIDE_PANEL, AskCard, Float, HoverCard, HoverKind, LabHeader, Legend, ResultsPanel, Stage, StageNote, Stepper, ZoomControls, type StepChip } from '@/features/lab';
import { FIT, HybridMap, spread, zoomView, type Mark, type MapNode, type View } from './HybridMap';

const PAL = ['#0088FF', '#CB30E0', '#FF8D28', '#34C759', '#FF2D55', '#00C0E8'];
interface MapData { nodes: MapNode[]; method: string; hidden: number }

export function HybridPage() {
  const toast = useToast();
  const projectTitle = useProjectTitle('Hybrid');
  const panels = usePanels('/hybrid', [STAGE_PANEL, SIDE_PANEL]);
  const [sample, setSample] = useState<Sample | null>(null);
  const [state, setState] = useState<IndexState | null>(null);
  const [user, setUser] = useState('');
  const [maps, setMaps] = useState<Record<string, MapData>>({});
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const [step, setStep] = useState<StepKey>('result');
  const [tab, setTab] = useState<Tab>('steps');
  const [sel, setSel] = useState<string | null>(null);
  const [view, setView] = useState<View>(FIT);
  const [hover, setHover] = useState<{ id: string; x: number; y: number } | null>(null);
  const [question, setQuestion] = useState(''); const [expect, setExpect] = useState('');
  const [answer, setAnswer] = useState(true);
  const [busy, lock] = useLock();
  const [docOpen, setDocOpen] = useState<string | null>(null);
  const mapsRef = useRef(maps); mapsRef.current = maps;
  const userRef = useRef(user); userRef.current = user;
  const bodyRef = useRef<HTMLDivElement>(null);

  const docs = useMemo(() => Object.fromEntries((sample?.docs ?? []).map((d) => [d.name, d])), [sample]);
  const users = sample?.users ?? [];
  const acls = useMemo(() => [...new Set((sample?.docs ?? []).map((d) => d.acl))].sort(), [sample]);
  const colors = useMemo(() => Object.fromEntries(acls.map((a, i) => [a, a === 'everyone' ? '#8E8E93' : PAL[i % PAL.length]])), [acls]);
  const title = (src: string) => docs[src]?.title || src;
  const run = runs[user];
  const ev: Ev = run?.ev ?? {};
  const map = maps[user];

  const loadMap = useCallback(async (u: string) => {
    if (mapsRef.current[u]) return;
    const m = await json<MapData>(withProject('/api/hybrid-map', { user: u }));
    spread(m.nodes);
    mapsRef.current = { ...mapsRef.current, [u]: m }; setMaps(mapsRef.current);
  }, []);

  const refresh = useCallback(async (u: string) => {
    const st = await json<IndexState>(withProject('/api/state')); setState(st);
    if (st.chunks && u) await loadMap(u);
  }, [loadMap]);

  useEffect(() => {
    (async () => {
      const s = await json<Sample>(withProject('/api/sample')); setSample(s); setState(s.state);
      const first = s.users[0]?.id ?? ''; setUser(first); await refresh(first);
    })().catch((e) => toast(e.message));
  }, []);

  const switchTo = useCallback(async (u: string) => {
    setUser(u); userRef.current = u; setSel(null); setView(FIT); setStep('result');
    await loadMap(u);
  }, [loadMap]);

  /* ---------- asking ---------- */
  const ask = useCallback((u: string) => new Promise<void>((resolve) => {
    const q = question.trim(); if (!q) { toast('Type a question first'); return resolve(); }
    const put = (fn: (e: Ev) => Ev) => setRuns((r) => ({ ...r, [u]: { ...r[u], ev: fn(r[u]?.ev ?? {}) } }));
    setRuns((r) => ({ ...r, [u]: { user: u, q, ev: {} } }));
    if (u === userRef.current) { setStep('embed'); setTab('steps'); setSel(null); }
    const handlers: Record<string, (d: any) => void> = {};
    for (const k of ['embed', 'dense', 'sparse', 'fuse', 'rerank', 'result', 'grade', 'answer', 'audit', 'summary', 'compare', 'map']) {
      handlers[k] = (d) => {
        put((e) => ({ ...e, [k]: d }));
        if (u === userRef.current && STEPS.some(([s]) => s === k) && !(k === 'rerank' && !d.enabled)) setStep(k as StepKey);
      };
    }
    handlers.error = (d) => toast(d.message);
    handlers.done = () => { put((e) => ({ ...e, done: true })); if (u === userRef.current) setStep('result'); };
    stream(withProject('/api/hybrid-ask', { user: u, q, answer }), handlers).done.then(resolve);
  }), [question, answer, toast]);

  const askAll = () => lock(async () => { const start = userRef.current; for (const u of users) { await switchTo(u.id); await ask(u.id); } await switchTo(start); });

  /* ---------- derived: marks on the map, steps, rows ---------- */
  const marks = useMemo<Record<string, Mark>>(() => {
    const out: Record<string, Mark> = {};
    const put = (list: any[] | undefined, kind: Mark['kind']) => (list ?? []).forEach((h, i) => (out[h.chunk] = { kind, n: h.rank ?? i + 1 }));
    if (step === 'dense') put(ev.dense?.hits, 'dense');
    if (step === 'sparse') put(ev.sparse?.hits, 'sparse');
    if (step === 'fuse') put(ev.fuse?.chunks.slice(0, 10), 'fuse');
    if (step === 'rerank') put(ev.rerank?.chunks.slice(0, 10), 'fuse');
    if (step === 'result') put(ev.result?.chunks, 'result');
    return out;
  }, [step, ev]);
  const info = (id: string) => ({
    dense: ev.dense?.hits.find((h: any) => h.chunk === id), sparse: ev.sparse?.hits.find((h: any) => h.chunk === id),
    fused: ev.fuse?.chunks.find((h: any) => h.chunk === id), result: (ev.result?.chunks.findIndex((h: any) => h.chunk === id) ?? -1) + 1,
  });
  const chips: StepChip[] = STEPS.filter(([k]) => k !== 'rerank' || ev.rerank?.enabled).map(([k, label]) => ({ key: k, label, icon: ICON[k], status: ev[k] ? 'done' : 'idle', ms: ev[k]?.dt_ms }));
  const select = (k: string) => { setStep(k as StepKey); setTab('steps'); setTimeout(() => document.getElementById('sec-' + k)?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 0); };
  const openChunk = (id: string) => { setSel(id); setHover(null); };
  const node = map?.nodes.find((n) => n.id === sel);

  const tabs: SegItem<Tab>[] = [
    { key: 'steps', label: 'Steps', icon: 'layers' }, { key: 'answer', label: 'Answer', icon: 'message-circle' },
    { key: 'metrics', label: 'Metrics', icon: 'scatter' }, { key: 'audit', label: 'Access check', icon: 'shield-check' },
  ];
  const hovered = hover && map?.nodes.find((n) => n.id === hover.id);
  const happy = !!state?.chunks;
  const gate = state && state.docs.some((d) => !d.indexed) && (
    <IndexGate state={state} onDone={async () => { setMaps({}); mapsRef.current = {}; await refresh(user); }} />);

  return (
    <div className="page">
      <LabHeader title={projectTitle} method="hybrid" users={users} user={user} onUser={switchTo} panels={panels} rightPanel={{ id: 'side', label: 'results' }} />
      <PanelLayout panels={panels} slots={[
        { id: 'stage', node: (
          <Stage>
            {map && <HybridMap nodes={map.nodes} colors={colors} marks={marks} selected={sel} view={view} onView={setView} query={ev.embed?.point ?? null}
              showLines={step === 'result'} onOpen={openChunk} onClear={() => setSel(null)} onHover={(id, x, y) => setHover(id ? { id, x, y } : null)} />}
            {happy && <>
              <Float at="tl"><Stepper steps={chips} current={step} onSelect={select} /></Float>
              <Float at="tr"><ZoomControls onIn={() => setView((v) => zoomView(v, 1.4))} onOut={() => setView((v) => zoomView(v, 1 / 1.4))} onFit={() => setView(FIT)} /></Float>
              <Legend items={acls.map((a) => ({ label: a, color: colors[a] }))} />
              <StageNote title="Closer on the map means closer in meaning. Only documents this user can read take part in the fit, so hidden ones cannot shape it. Labels are nudged apart so they do not overlap.">
                {map ? `${map.method === 'umap' ? 'UMAP' : 'PCA (install umap-learn for UMAP)'} map of ${map.nodes.length} documents${map.hidden ? ` · ${map.hidden} hidden from ${user}` : ''}` : 'Building the map...'}
              </StageNote>
            </>}
            {happy && gate ? <Float at="br">{gate}</Float> : gate}
            {hovered && hover && (
              <HoverCard x={hover.x} y={hover.y}>
                <h5>{hovered.label}</h5>
                <div className="meta">{hovered.source} · {hovered.acl} · chunk {hovered.index + 1}, {hovered.tokens} tokens</div>
                {(() => { const i = info(hovered.id); const bits = [i.result && `result #${i.result}`, i.dense && `dense #${i.dense.rank} · ${score(i.dense.score)}`, i.sparse && `keyword #${i.sparse.rank} · ${score(i.sparse.score)}`].filter(Boolean);
                  return bits.length ? <div className="meta" style={{ color: 'var(--blue)' }}>{bits.join(' · ')}</div> : null; })()}
                <p className="tx">{clip(hovered.text, 480)}</p><HoverKind>Click to open</HoverKind>
              </HoverCard>
            )}
          </Stage>) },
        { id: 'side', node: (
          <div className="side">
            <AskCard question={question} onQuestion={(v) => { setQuestion(v); setExpect(''); }} questions={sample?.questions ?? []} method="hybrid"
              onPick={(q: Question) => { setQuestion(q.text); setExpect(q.note ?? ''); if (q.as && q.as !== user) switchTo(q.as); }} expect={expect}
              answer={answer} onAnswer={setAnswer} busy={busy} onAsk={() => lock(() => ask(user))} onAskAll={askAll} />
            <ResultsPanel tabs={tabs} tab={tab} onTab={setTab} bodyRef={bodyRef}>
              {!run ? <Empty>Ask a question as <b>{user}</b>. Every step shows up here and lights up the map.</Empty>
                : tab === 'steps' ? <Steps ev={ev} step={step} sel={sel} title={title} onSelect={(k) => setStep(k)} onOpen={openChunk} onAnswer={() => setTab('answer')} />
                : tab === 'answer' ? <Answer ev={ev} title={title} />
                : tab === 'metrics' ? <Metrics ev={ev} runs={runs} user={user} />
                : <Audit ev={ev} user={user} />}
            </ResultsPanel>
          </div>) },
      ]} />
      <ChunkDialog node={node} colors={colors} info={node ? info(node.id) : null} onClose={() => setSel(null)} onAccess={() => node && setDocOpen(node.source)} />
      <DocDialog name={docOpen} users={users} onClose={() => setDocOpen(null)} onDeleted={() => location.reload()} />
    </div>
  );
}

