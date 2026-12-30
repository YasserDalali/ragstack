import type { IconName } from '@/lib/icons';
import type { Ev } from '@/lib/types';
import type { GraphEngine, Marks } from '@/lib/graph/engine';

export type StepKey = 'query' | 'dense' | 'facts' | 'filter' | 'subgraph' | 'seeds' | 'ppr' | 'result' | 'grade' | 'answer' | 'audit';
export const PIPE: [StepKey, string][] = [['query', 'Query'], ['dense', 'Dense'], ['facts', 'Fact match'], ['filter', 'LLM filter'], ['subgraph', 'Subgraph'],
  ['seeds', 'Seeds'], ['ppr', 'PageRank'], ['result', 'Documents'], ['grade', 'Grade'], ['answer', 'Answer'], ['audit', 'Audit']];
export const ICON: Record<string, IconName> = { query: 'search', dense: 'target', facts: 'text-search', filter: 'sparkles', subgraph: 'share-2', seeds: 'star', ppr: 'git-merge',
  result: 'file-text', grade: 'circle-check', answer: 'message-circle', audit: 'shield-check', fallback: 'circle-alert', error: 'circle-alert' };
export const COLOR: Record<string, string> = { query: 'var(--blue)', dense: 'var(--blue)', facts: 'var(--orange)', filter: 'var(--purple)', subgraph: 'var(--indigo)', seeds: 'var(--purple)',
  ppr: 'var(--blue)', result: 'var(--green)', grade: 'var(--green)', answer: 'var(--blue)', audit: 'var(--green)', fallback: 'var(--red)', error: 'var(--red)' };
export const LLM_STEPS = new Set(['filter', 'grade', 'answer']);
export const SUB: Record<string, string> = {
  query: 'The question and the user it is asked as.', dense: 'Embedding search over the documents this user may read. It gives a baseline.',
  facts: 'Match the question to stored facts by embedding similarity. These are only candidates.', filter: 'The LLM keeps the candidate facts that help answer the question.',
  subgraph: "Load this user's visible entities, documents and relationships for PageRank.", seeds: 'Where the walk starts: entities from the kept facts, plus the top dense documents.',
  ppr: 'Personalized PageRank spreads weight over relationships. Entities that connect the seeds gain mass.', result: 'Documents ranked by the PageRank mass they collect.',
  grade: 'An LLM judges whether the top documents contain the answer.', answer: 'The LLM writes a cited answer from the top documents.',
  audit: 'Every step above is checked against what this user may not read.', fallback: 'The filter kept nothing, so the run fell back to dense results.',
};
export const SCOPED = ['steps', 'answer', 'metrics', 'audit'];
export type Event = [string, Ev];
export interface GRun { user: string; q: string; events: Event[]; start?: Ev; summary?: Ev; audit?: Ev; compare?: Ev; error?: string; done?: boolean }

/** Ring colours for every node a step touched, up to and including the step in focus, so any step can be replayed. */
export function marksFor(events: Event[], focus: string): Marks {
  const marks: Marks = {};
  const upto = PIPE.findIndex((p) => p[0] === focus);
  const mark = (id: string | undefined, c: string, w: number) => { if (id) marks[id] = { ...(marks[id] || {}), c, w }; };
  for (const [step, d] of events) {
    if (PIPE.findIndex((p) => p[0] === step) > upto) continue;
    if (step === 'facts') d.candidates.forEach((f: Ev) => { mark(f.s_id, 'var(--yellow)', 3); mark(f.o_id, 'var(--yellow)', 3); });
    if (step === 'filter') d.kept.forEach((f: Ev) => { mark(f.s_id, 'var(--green)', 4); mark(f.o_id, 'var(--green)', 4); });
    if (step === 'seeds') Object.keys(d.weights).forEach((id) => mark(id, 'var(--purple)', 4));
    if (step === 'ppr') { const m = Math.max(...(Object.values(d.scores) as number[]), 1e-9); Object.entries(d.scores as Record<string, number>).forEach(([id, v]) => { marks[id] = { ...(marks[id] || { c: '#8E8E93', w: 1.5 }), pr: (v / m) * 0.9 }; }); }
    if (step === 'result') d.chunks.forEach((c: Ev) => mark(c.chunk, 'var(--red)', 4));
  }
  return marks;
}

/** What the answer actually rested on, plus one ring of neighbours. Passages that were only looked up are most of the graph and none of the reasoning. */
export function usedIds(events: Event[], g: GraphEngine): Set<string> {
  const core = new Set<string>(), chunks = new Set<string>();
  if (!events.length) return core;
  const ev = Object.fromEntries(events) as Record<string, Ev>, isChunk = (i: string) => g.byId[i]?.kind === 'chunk';
  const facts: Ev[] = ev.filter?.kept ?? (ev.facts?.candidates ?? []).slice(0, 5);  // kept facts, or the best few while the run is going
  facts.forEach((f) => { core.add(f.s_id); core.add(f.o_id); });
  if (ev.seeds) Object.keys(ev.seeds.weights).filter((i) => !isChunk(i)).forEach((i) => core.add(i));  // entity seeds only
  const cited: Ev[] = ev.answer?.citations ?? [];
  if (cited.length) cited.forEach((c) => chunks.add(c.chunk_id));
  else if (ev.result) ev.result.chunks.slice(0, 3).forEach((c: Ev) => chunks.add(c.chunk));
  const out = new Set<string>([...core, ...chunks]);
  const best = (ns: (typeof g.nodes[number] | undefined)[], n: number) => ns.filter(Boolean).sort((a, b) => (b!.degree || 0) - (a!.degree || 0)).slice(0, n);
  const nbr = (id: string, kinds: string[], skipChunks: boolean) => g.edges.filter((e) => kinds.includes(e.kind) && (e.a === id || e.b === id)).map((e) => g.byId[e.a === id ? e.b : e.a]).filter((n) => n && !(skipChunks && n.kind === 'chunk'));
  core.forEach((id) => best(nbr(id, ['fact', 'synonym'], true), 3).forEach((n) => out.add(n!.id)));  // neighbours of what was used
  chunks.forEach((id) => best(nbr(id, ['mention'], false), 3).forEach((n) => out.add(n!.id)));       // a passage keeps its best entities beside it
  return out;
}
