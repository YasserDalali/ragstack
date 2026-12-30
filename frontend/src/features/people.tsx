import { useEffect, useRef, useState } from 'react';
import { Icon } from '@/lib/icons';
import { json, post, withProject, currentProject } from '@/lib/api';
import type { Question, User } from '@/lib/types';
import { Badge, Button, Dialog, Field, Select, Segmented, Sheet, Spinner, Tag, useToast } from '@/ui';
import { cx } from '@/ui';

/* ---------- roles: what a user can read, as an icon, a colour and a name ---------- */
const GROUP_TONE: Record<string, string> = { g1: '#CB30E0', g2: '#FF8D28', g3: '#34C759', g4: '#FF383C' };
export function roleOf(user: User, users: User[]) {
  const all = new Set(users.flatMap((u) => u.groups));
  if (user.groups.length && user.groups.length >= all.size) return { name: 'Every group', icon: 'shield-check', tone: '#6155F5' };
  if (user.groups.length) return { name: 'Public + ' + user.groups.join(', '), icon: 'users', tone: GROUP_TONE[user.groups[0]] ?? '#0088FF' };
  if (user.direct) return { name: `Public + ${user.direct} direct grant${user.direct > 1 ? 's' : ''}`, icon: 'user-check', tone: '#00C3D0' };
  return { name: 'Public documents only', icon: 'globe', tone: '#8E8E93' };
}

export function RoleChip({ user, users }: { user: User; users: User[] }) {
  const r = roleOf(user, users);
  return (
    <span className="role">
      <span className="ico" style={{ background: r.tone }}><Icon name={r.icon} size={17} /></span>
      <span className="who"><b>{user.id}</b><small>{r.name}</small></span>
    </span>
  );
}

/** Closes a popover on an outside press or Escape. */
function usePopover<T extends HTMLElement>(open: boolean, close: () => void) {
  const ref = useRef<T>(null);
  useEffect(() => {
    if (!open) return;
    const down = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) close(); };
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') close(); };
    document.addEventListener('mousedown', down); document.addEventListener('keydown', key);
    return () => { document.removeEventListener('mousedown', down); document.removeEventListener('keydown', key); };
  }, [open, close]);
  return ref;
}

/** A listbox with icons and subtitles, in place of a native <select>. */
export function UserPicker({ users, value, onChange }: { users: User[]; value: string; onChange: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const ref = usePopover<HTMLDivElement>(open, () => setOpen(false));
  const btn = useRef<HTMLButtonElement>(null);
  const cur = users.find((u) => u.id === value) ?? users[0];
  if (!cur) return null;
  const move = (e: React.KeyboardEvent) => {
    const opts = [...(ref.current?.querySelectorAll<HTMLElement>('[role=option]') ?? [])]; const i = opts.indexOf(document.activeElement as HTMLElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); opts[(i + 1) % opts.length]?.focus(); }
    if (e.key === 'ArrowUp') { e.preventDefault(); opts[(i - 1 + opts.length) % opts.length]?.focus(); }
    if (e.key === 'Escape') { setOpen(false); btn.current?.focus(); }
  };
  return (
    <div className="picker" ref={ref}>
      <button ref={btn} type="button" aria-haspopup="listbox" aria-expanded={open} aria-label="Ask as" onClick={() => { setOpen(!open); }}>
        <RoleChip user={cur} users={users} /><Icon name="chevron-down" size={16} />
      </button>
      {open && (
        <div className="pop glass" role="listbox" onKeyDown={move}>
          {users.map((u) => (
            <button key={u.id} type="button" role="option" aria-selected={u.id === cur.id} autoFocus={u.id === cur.id}
              onClick={() => { setOpen(false); btn.current?.focus(); onChange(u.id); }}>
              <RoleChip user={u} users={users} />{u.id === cur.id && <Icon name="check" size={16} />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/* ---------- suggested questions ---------- */
const GOALS: Record<string, { label: string; color: string; bg: string; icon: string }> = {
  permission: { label: 'No permission', color: '#FF383C', bg: '#FF383C16', icon: 'lock' },
  insufficient: { label: 'Not enough information', color: 'var(--orange-ink)', bg: '#FF8D2822', icon: 'circle-alert' },
  correct: { label: 'Answers correctly', color: 'var(--green-ink)', bg: '#34C75920', icon: 'circle-check' },
  usecase: { label: 'Use case', color: 'var(--blue-ink)', bg: '#0088FF1c', icon: 'lightbulb' },
};

/** A compact button that opens the suggested questions, so they take no room until wanted. */
export function SuggestMenu({ questions, method, onPick }: { questions: Question[]; method: 'hybrid' | 'graph'; onPick: (q: Question) => void }) {
  const list = questions.filter((q) => !q.for || q.for.includes(method));
  const [open, setOpen] = useState(false);
  const ref = usePopover<HTMLDivElement>(open, () => setOpen(false));
  if (!list.length) return null;
  return (
    <div className="suggest" ref={ref}>
      <button type="button" className="suggest-btn" aria-haspopup="true" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span style={{ color: 'var(--orange)', display: 'inline-flex' }}><Icon name="star" size={16} /></span>Suggested questions<Icon name="chevron-down" size={16} />
      </button>
      {open && (
        <div className="suggest-pop glass" role="menu">
          {list.map((q, i) => {
            const g = GOALS[q.goal ?? ''] ?? GOALS.usecase;
            return (
              <button key={i} type="button" role="menuitem" className="suggest-q" onClick={() => { setOpen(false); onPick(q); }}>
                <span className="top"><Tag color={g.color} bg={g.bg} icon={g.icon}>{g.label}</Tag><i title="Asked as this user">{q.as}</i></span>
                <span>{q.text}</span><span className="why">{q.note}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

/* ---------- who may read one document ---------- */
export function DocDialog({ name, users, onClose, onDeleted }: { name: string | null; users: User[]; onClose: () => void; onDeleted: () => void }) {
  const toast = useToast();
  const [d, setD] = useState<{ acl: string; readers: string[]; users: string[] } | null>(null);
  const [example, setExample] = useState(false);
  const [sure, setSure] = useState(false);
  useEffect(() => {
    setD(null); setSure(false);
    if (!name) return;
    (async () => {
      try {
        const doc = await json(withProject('/api/doc', { name }));
        const p = currentProject();
        setExample(!p || !!(await json('/api/projects')).find((x: any) => x.id === p && x.example));
        setD(doc);
      } catch (e) { toast((e as Error).message); onClose(); }
    })();
  }, [name]);
  const mine = (id: string): User => users.find((u) => u.id === id) ?? { id, groups: [], direct: 0 };
  const nope = d ? d.users.filter((id) => !d.readers.includes(id)) : [];
  return (
    <Dialog open={!!name && !!d} onClose={onClose} title={name ?? ''} subtitle={d && <span className="acl">{d.acl}</span>}
      footer={<>
        {example ? <span className="muted xs" style={{ marginRight: 'auto' }}>Examples keep their documents fixed.</span>
          : <Button tone={sure ? 'danger' : 'ghost'} icon="trash" style={{ marginRight: 'auto' }} onClick={async () => {
            if (!sure) return setSure(true);
            try { await json(withProject('/api/doc', { name: name! }), { method: 'DELETE' }); toast('Document deleted'); onClose(); onDeleted(); } catch (e) { toast((e as Error).message); }
          }}>{sure ? 'Delete it from search?' : 'Delete document'}</Button>}
        <Button tone="secondary" onClick={onClose}>Close</Button>
      </>}>
      {d && <>
        <h4 className="eyebrow">Can read ({d.readers.length})</h4>
        <div className="who-list">{d.readers.map((id) => <div key={id}><RoleChip user={mine(id)} users={users} /></div>)}
          {!d.readers.length && <p className="muted">Nobody. Without a grant, a document stays closed.</p>}</div>
        {nope.length > 0 && <><h4 className="eyebrow">Cannot read ({nope.length})</h4><div className="who-list">{nope.map((id) => <div key={id} className="no"><RoleChip user={mine(id)} users={users} /></div>)}</div></>}
      </>}
    </Dialog>
  );
}

/* ---------- settings: which language model the lab uses ---------- */
interface LlmState { provider: 'claude-code' | 'anthropic' | 'offline' | 'server'; active: string; model: string; models: string[]; has_key: boolean; claude_code_found: boolean }
const HINT = {
  'claude-code': 'Uses the Claude Code you are already signed in to on this machine. No key to paste.',
  anthropic: "Calls the Anthropic API directly. The key stays in this server's memory and is gone when it stops.",
  offline: 'A scripted stand-in with no network. Retrieval works, answers are canned.',
  server: 'Set where the lab was started. Pick another one here to replace it until the lab stops.',
};

export function SettingsSheet({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [s, setS] = useState<LlmState | null>(null);
  const [key, setKey] = useState('');
  const [status, setStatus] = useState<React.ReactNode>(null);
  useEffect(() => { if (open) { setKey(''); setStatus(null); json<LlmState>('/api/settings').then(setS).catch(() => {}); } }, [open]);
  const test = async () => {
    setStatus(<span><Spinner />Testing...</span>);
    const r = await post('/api/settings/test');
    setStatus(r.ok ? <Badge tone="ok">Connected in {(r.ms / 1000).toFixed(1)} s</Badge> : <Badge tone="warn">{r.error}</Badge>);
  };
  const save = async () => {
    if (!s) return;
    try { if (s.provider !== 'server') setS(await post('/api/settings', { provider: s.provider, model: s.model, api_key: key || null })); setKey(''); await test(); }
    catch (e) { setStatus(<Badge tone="warn">{(e as Error).message}</Badge>); }
  };
  const providerStatus = !s ? null : s.provider === 'claude-code'
    ? (s.claude_code_found ? <Badge tone="ok">Claude Code found</Badge> : <Badge tone="warn">The claude command was not found</Badge>)
    : s.provider === 'anthropic' ? (s.has_key ? <Badge tone="ok">A key is set</Badge> : <Badge tone="warn">No key yet</Badge>) : null;
  return (
    <Sheet open={open} onClose={onClose} title="Settings" action={<Button tone="ghost" small onClick={onClose}>Done</Button>}
      footer={<><Button tone="secondary" onClick={test}>Test</Button><Button onClick={save}>Save and test</Button></>}>
      {s && <div className="card pad">
        <div><div style={{ fontWeight: 600 }}>Language model</div><p className="muted sm">Used to read documents, filter facts and write answers.</p></div>
        <p className="sm">In use: <b>{s.active}</b></p>
        <Segmented label="Provider" value={s.provider as Exclude<LlmState['provider'], 'server'>} onChange={(provider) => { setS({ ...s, provider }); setStatus(null); }}
          items={[{ key: 'claude-code', label: 'Claude Code' }, { key: 'anthropic', label: 'API key' }, { key: 'offline', label: 'Offline' }]} />
        <p className="muted sm">{HINT[s.provider]}</p>
        <Field label="Model"><Select value={s.model} disabled={s.provider === 'offline' || s.provider === 'server'} onChange={(e) => setS({ ...s, model: e.target.value })}>{s.models.map((m) => <option key={m}>{m}</option>)}</Select></Field>
        {s.provider === 'anthropic' && <Field label="Anthropic API key"><input className="input" type="password" autoComplete="off" spellCheck={false} placeholder="sk-ant-..." value={key} onChange={(e) => setKey(e.target.value)} /></Field>}
        <div aria-live="polite" className={cx('sm')}>{status ?? providerStatus}</div>
      </div>}
    </Sheet>
  );
}
