/** Everything the Hybrid and Graph labs have in common: header, stage furniture, ask card, results panel and the
 * pieces that fill it. A lab page supplies data; it never styles anything of its own. */
import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { Icon, type IconName } from '@/lib/icons';
import type { Check, Question, User } from '@/lib/types';
import { ms as fmtMs } from '@/lib/format';
import { AppHeader, BackLink, Badge, Bar, Button, Card, cx, Group, GroupButton, IconButton, IconTile, Kpi, Segmented, Spinner, Switch, Textarea, type Panels, type SegItem } from '@/ui';
import { SettingsSheet, SuggestMenu, UserPicker } from './people';

/** The same three columns on both lab pages, so panels size, hide and remember themselves identically. */
export const STAGE_PANEL = { id: 'stage' };
export const SIDE_PANEL = { id: 'side', w: 420, min: 300, max: 700, label: 'results' };
export const CORPUS_PANEL = { id: 'left', w: 340, min: 260, max: 520, label: 'corpus' };

/* ---------- header ---------- */
export function LabHeader({ title, method, users, user, onUser, panels, leftPanel, rightPanel }: {
  title: string; method: 'hybrid' | 'graph'; users: User[]; user: string; onUser: (id: string) => void;
  panels: Panels; leftPanel?: { id: string; label: string }; rightPanel: { id: string; label: string };
}) {
  const [settings, setSettings] = useState(false);
  const toggle = (p: { id: string; label: string }, icon: IconName) => (
    <IconButton icon={icon} pressed={!panels.hidden(p.id)} label={(panels.hidden(p.id) ? 'Show ' : 'Hide ') + p.label + ' panel'} onClick={() => panels.toggle(p.id)} />
  );
  return (
    <>
      <AppHeader crumbs={<>
        {leftPanel && toggle(leftPanel, 'panel-left')}
        <BackLink>Projects</BackLink><span className="muted">/</span><span className="crumb-title">{title}</span>
        <Badge tone={method === 'graph' ? 'graph' : 'blue'}>{method === 'graph' ? 'Graph' : 'Hybrid'}</Badge>
      </>}>
        <span className="sm muted hide-narrow">Ask as</span>
        {users.length > 0 && <UserPicker users={users} value={user} onChange={onUser} />}
        {toggle(rightPanel, 'panel-right')}
        <IconButton icon="settings" size={22} label="Settings" onClick={() => setSettings(true)} />
      </AppHeader>
      <SettingsSheet open={settings} onClose={() => setSettings(false)} />
    </>
  );
}

/* ---------- stage: the card that holds the picture, and the glass furniture floating over it ---------- */
export function Stage({ children, className }: { children: ReactNode; className?: string }) {
  return <Card className={cx('stage', className)}>{children}</Card>;
}
export function Float({ at, children, column }: { at: 'tl' | 'tl2' | 'tr' | 'bl' | 'br'; children: ReactNode; column?: boolean }) {
  return <div className={cx('float', at, column && 'col')}>{children}</div>;
}

export interface StepChip { key: string; label: string; icon: IconName; status: 'idle' | 'run' | 'done' | 'bad'; ms?: number | null }
/** The retrieval steps as one glass capsule. Icons only until you hover; the open step shows its name and time. */
export function Stepper({ steps, current, onSelect }: { steps: StepChip[]; current: string; onSelect: (key: string) => void }) {
  return (
    <Group label="Retrieval steps" className="stepper">
      {steps.map((s) => (
        <button key={s.key} type="button" className={cx('chip', s.status)} title={s.label} aria-label={s.label}
          aria-pressed={(s.status === 'done' || s.status === 'bad') && current === s.key} disabled={s.status === 'idle' || s.status === 'run'} onClick={() => onSelect(s.key)}>
          <Icon name={s.icon} size={15} /><span className="lab">{s.label}</span>
          {s.ms != null && <small>{fmtMs(s.ms)}</small>}
        </button>
      ))}
    </Group>
  );
}

export function ZoomControls({ onIn, onOut, onFit, fitDisabled }: { onIn: () => void; onOut: () => void; onFit?: () => void; fitDisabled?: boolean }) {
  return (
    <Group vertical label="Zoom">
      <GroupButton icon="plus" label="Zoom in" onClick={onIn} />
      <GroupButton icon="minus" label="Zoom out" onClick={onOut} />
      {onFit && <GroupButton icon="maximize" label="Fit all" onClick={onFit} disabled={fitDisabled} />}
    </Group>
  );
}

export interface LegendItem { label: string; color?: string; shape?: 'dot' | 'square' | 'dashed' | 'ring' }
export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <div className="legend glass">
      {items.map((it) => (
        <span key={it.label}>
          {it.color && <i className={it.shape ?? 'dot'} style={{ '--c': it.color } as CSSProperties} />}{it.label}
        </span>
      ))}
    </div>
  );
}
export const StageNote = ({ children, title }: { children: ReactNode; title?: string }) => <div className="stage-note" title={title}>{children}</div>;

/** A glass pill with a short message and one action, e.g. "Only what this query used. Show all". */
export function ScopeBar({ children, action, onAction }: { children: ReactNode; action: string; onAction: () => void }) {
  return <div className="scopebar glass"><span>{children}</span><button type="button" onClick={onAction}>{action}</button></div>;
}

/** A glass card that follows the pointer, clamped inside the window. */
export function HoverCard({ x, y, children }: { x: number; y: number; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: x + 16, top: y + 18 });
  useLayoutEffect(() => {
    const w = ref.current?.offsetWidth ?? 300, h = ref.current?.offsetHeight ?? 120;
    setPos({ left: Math.max(8, x + 16 + w > innerWidth - 8 ? x - w - 16 : x + 16), top: Math.max(8, Math.min(y + 18, innerHeight - h - 8)) });
  }, [x, y, children]);
  return <div ref={ref} className="hovercard glass" style={pos}>{children}</div>;
}
export const HoverKind = ({ children }: { children: ReactNode }) => <div className="eyebrow">{children}</div>;

/* ---------- ask card ---------- */
export function AskCard({ question, onQuestion, questions, method, onPick, expect, answer, onAnswer, extra, busy, onAsk, onAskAll, askLabel = 'Ask' }: {
  question: string; onQuestion: (v: string) => void; questions: Question[]; method: 'hybrid' | 'graph'; onPick: (q: Question) => void; expect?: string;
  answer: boolean; onAnswer: (v: boolean) => void; extra?: ReactNode; busy: boolean; onAsk: () => void; onAskAll: () => void; askLabel?: string;
}) {
  return (
    <Card glass className="ask">
      <Textarea rows={3} value={question} placeholder="Ask something about this project" aria-label="Question"
        onChange={(e) => onQuestion(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey) && !busy) onAsk(); }} />
      <SuggestMenu questions={questions} method={method} onPick={onPick} />
      {expect && <p className="expect">{expect}</p>}
      <div className="ask-options">
        <Switch checked={answer} onChange={onAnswer} title="After retrieval, the LLM writes a cited answer from the top documents. Untick for retrieval only, which is faster and free.">Write an answer</Switch>
        {extra}
      </div>
      <div className="ask-actions">
        <Button style={{ flex: 1 }} onClick={onAsk} busy={busy}>{busy ? 'Asking' : askLabel}</Button>
        <Button tone="secondary" disabled={busy} onClick={onAskAll} title="Ask the same question as every user, one after another">All users</Button>
      </div>
    </Card>
  );
}

/* ---------- results panel ---------- */
export function ResultsPanel<K extends string>({ tabs, tab, onTab, children, bodyRef }: { tabs: SegItem<K>[]; tab: K; onTab: (k: K) => void; children: ReactNode; bodyRef?: React.Ref<HTMLDivElement> }) {
  return (
    <Card glass className="results">
      <Segmented items={tabs} value={tab} onChange={onTab} label="Results" collapse />
      <div className="results-body" ref={bodyRef} aria-live="polite">{children}</div>
    </Card>
  );
}

export function StepSection({ id, title, sub, ms, icon, color, active, onSelect, children }: {
  id: string; title: string; sub?: ReactNode; ms?: number | null; icon: IconName; color: string; active?: boolean; onSelect?: () => void; children?: ReactNode;
}) {
  return (
    <section className={cx('sec', active && 'on')} id={'sec-' + id}>
      <header onClick={onSelect}>
        <IconTile icon={icon} color={color} />
        <div><b>{title}</b>{sub && <div className="sm muted">{sub}</div>}</div>
        {ms != null && <small>{fmtMs(ms)}</small>}
      </header>
      {children}
    </section>
  );
}

/** One ranked thing: documents, chunks, entities, seeds. Rank, title, score, an optional bar, an optional snippet. */
export function RankedRow({ rank, title, score, tag, bar, text, selected, onClick, hint, footer }: {
  rank: number | string; title: ReactNode; score?: ReactNode; tag?: { label: string; title?: string }; bar?: ReactNode; text?: ReactNode;
  selected?: boolean; onClick?: () => void; hint?: string; footer?: ReactNode;
}) {
  const act = onClick ? { role: 'button', tabIndex: 0, onClick, title: hint, onKeyDown: (e: React.KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onClick(); } } } : {};
  return (
    <div className={cx('rrow', selected && 'sel', onClick && 'act')} {...act}>
      <span className="n">{rank}</span>
      <span className="ti"><span className="t">{title}</span>{tag && <span className="both" title={tag.title}>{tag.label}</span>}</span>
      <span className="sc">{score}</span>
      {bar && <div className="full">{bar}</div>}
      {text && <div className="full tx">{text}</div>}
      {footer && <div className="full">{footer}</div>}
    </div>
  );
}
export const Rows = ({ children, empty = 'Nothing matched.' }: { children: ReactNode[] | ReactNode; empty?: string }) =>
  (Array.isArray(children) && !children.length) ? <p className="sm muted pad-y">{empty}</p> : <div className="rows">{children}</div>;

/** Splits a list into "only here", "both" and "only there" with one stacked bar and three counts. */
export function Venn({ parts }: { parts: { label: string; n: number; color: string }[] }) {
  return (
    <div className="venn">
      <div className="split">{parts.map((p) => <i key={p.label} style={{ flex: p.n, background: p.color }} />)}</div>
      <div className="venn-legend">{parts.map((p) => <span key={p.label}><b>{p.n}</b> {p.label}</span>)}</div>
    </div>
  );
}

/** Which of the top results the access rules held back from this user. */
export function WithheldNote({ same, total, withheld }: { same: boolean; total: number; withheld: { rank: number; label: string; onClick?: () => void }[] }) {
  if (same) return <p className="sm muted pad-top">This user can read everything, so nothing was withheld.</p>;
  return (
    <div className="pad-top">
      <Badge tone={withheld.length ? 'warn' : 'ok'}>{withheld.length} of the top {total} withheld by access rules</Badge>
      {withheld.map((w) => (
        <p key={w.rank} className={cx('sm muted', w.onClick && 'link')} onClick={w.onClick}>#{w.rank} {w.label}</p>
      ))}
    </div>
  );
}

/* ---------- answer ---------- */
export const Cite = ({ n }: { n: number | string }) => <span className="cite">{n}</span>;
export function AnswerView({ text, refused, reason, citations, evidence, footer }: {
  text: string; refused?: boolean; reason?: string; citations: { index: number; label: string; onClick?: () => void }[]; evidence?: { label: string; onClick?: () => void }[]; footer?: ReactNode;
}) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <div className="answer">
      {refused
        ? <><Badge tone="warn">Declined to answer</Badge><p className="gap">{reason || 'Not enough evidence in the documents this user can read.'}</p></>
        : <p>{parts.map((p, i) => { const m = /^\[(\d+)\]$/.exec(p); return m ? <Cite key={i} n={m[1]} /> : p; })}</p>}
      {citations.length > 0 && <><h4 className="eyebrow">Sources</h4>{citations.map((c) => <p key={c.index} className={cx('sm src', c.onClick && 'link')} onClick={c.onClick}><Cite n={c.index} /> {c.label}</p>)}</>}
      {evidence && evidence.length > 0 && <><h4 className="eyebrow">Evidence the model read</h4>{evidence.map((c, i) => <p key={i} className={cx('sm muted src', c.onClick && 'link')} onClick={c.onClick}>{c.label}</p>)}</>}
      {footer && <p className="xs muted gap-lg">{footer}</p>}
    </div>
  );
}

/* ---------- access audit ---------- */
export function AuditView({ leaks, summary, checks, onLeak }: { leaks: number; summary: ReactNode; checks: Check[]; onLeak?: (name: string) => void }) {
  const ok = leaks === 0;
  return (
    <div>
      <div className={cx('verdict', ok ? 'ok' : 'no')}>
        <div className="big">{ok ? '0 leaks' : leaks + ' leaks'}</div>
        <p className="sm muted">{summary}</p>
      </div>
      <div className="list">
        {checks.map((c) => (
          <div className="check" key={c.name}>
            <span className={c.count ? 'bad' : 'ok'}><Icon name={c.count ? 'circle-alert' : 'check'} size={16} /></span>
            <div><div className="check-name">{c.name}</div>
              <div className="sm muted">{c.why}{c.count > 0 && <> · {c.leaked.map((x, i) => <span key={x}>{i > 0 && ', '}<span className={cx('bad', onLeak && 'link')} onClick={() => onLeak?.(x)}>{x}</span></span>)}</>}</div></div>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ---------- metrics ---------- */
export function MetricsView({ heading, kpis, note, times, history }: {
  heading?: ReactNode; kpis: { value: ReactNode; label: string }[]; note?: ReactNode;
  times?: { label: string; ms: number; llm?: boolean }[]; history?: { head: string[]; rows: ReactNode[][] };
}) {
  const max = Math.max(1, ...(times ?? []).map((t) => t.ms));
  return (
    <div className="metrics">
      {heading && <h4 className="eyebrow">{heading}</h4>}
      {kpis.length > 0 && <div className="kpis">{kpis.map((k) => <Kpi key={k.label} {...k} />)}</div>}
      {note && <p className="xs muted">{note}</p>}
      {times && times.map((t) => (
        <div className="timerow" key={t.label}><span>{t.label}</span><Bar value={t.ms} max={max} color={t.llm ? 'var(--purple)' : 'var(--blue)'} /><span>{fmtMs(t.ms)}</span></div>
      ))}
      {history && history.rows.length > 0 && <>
        <h4 className="eyebrow">Run history</h4>
        <table><thead><tr>{history.head.map((h, i) => <th key={h} className={i ? 'r' : ''}>{h}</th>)}</tr></thead>
          <tbody>{history.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className={j ? 'r' : ''}>{c}</td>)}</tr>)}</tbody></table>
      </>}
    </div>
  );
}

export const Pending = ({ children }: { children: ReactNode }) => <p className="sm muted pad-y"><Spinner />{children}</p>;
