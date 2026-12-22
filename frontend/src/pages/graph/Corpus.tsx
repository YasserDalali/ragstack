import { useMemo } from 'react';
import type { IndexState } from '@/lib/types';
import { Badge, Button, Card, ConfirmButton, SectionTitle } from '@/ui';

const groupTitle = (a: string) => a === 'everyone' ? 'Everyone' : a === 'nobody' ? 'Nobody' : a.includes(', ') || a.startsWith('user:') ? 'Shared: ' + a.replace(/group:|user:/g, '').replace(/, /g, ' + ') : 'Group ' + a.replace('group:', '');
const groupHint = (a: string) => a === 'everyone' ? 'Readable by every user, even one with no groups.' : a === 'nobody' ? 'No grant at all, so nobody can read it. Deny is the default.'
  : a.includes(', ') || a.startsWith('user:') ? 'Readable by ' + a.replace(/group:/g, 'members of ').replace(/user:/g, 'the user ').replace(/, /g, ' and ') + '.' : 'Readable only by members of ' + a.replace('group:', '') + '.';

/** The corpus: what is indexed, grouped by who may read it, and the controls to index or reset it. */
export function CorpusPanel({ state, sel, onSel, readable, ghosts, busy, progress, onIndex, onReset, onOpenDoc }: {
  state: IndexState; sel: Set<string>; onSel: (s: Set<string>) => void; readable: (acl: string) => boolean; ghosts: boolean; busy: boolean;
  progress: number; onIndex: () => void; onReset: () => void; onOpenDoc: (name: string) => void;
}) {
  const groups = useMemo(() => {
    const by: Record<string, typeof state.docs> = {};
    state.docs.forEach((d) => (by[d.acl] ||= []).push(d));
    return Object.keys(by).sort((x, y) => (x === 'everyone' ? -1 : y === 'everyone' ? 1 : x.localeCompare(y))).map((k) => [k, by[k]] as const);
  }, [state.docs]);
  const todo = state.docs.filter((d) => sel.has(d.acl) && !d.graph).length;
  const indexed = state.docs.filter((d) => d.graph).length;
  const label = !sel.size ? 'Tick a group' : todo ? `Index ${todo} document${todo === 1 ? '' : 's'}` : 'All indexed';
  return (
    <Card glass className="corpus">
      <SectionTitle icon="database" color="var(--blue)" right={`${indexed}/${state.docs.length} indexed`}>Corpus</SectionTitle>
      <div className="stat-line">
        {([['documents', 'documents'], ['facts', 'facts'], ['phrases', 'entities'], ['synonyms', 'synonym links'], ['users', 'users']] as const).map(([k, l]) => <span key={k}><b>{state[k]}</b> {l}</span>)}
      </div>
      <div>
        {groups.map(([acl, docs]) => (
          <div className="corpus-group" key={acl}>
            <label className="corpus-head" data-tip={groupHint(acl) + ' Tick it to include this group when you press Index.'}>
              <input type="checkbox" checked={sel.has(acl)} onChange={(e) => { const n = new Set(sel); if (e.target.checked) n.add(acl); else n.delete(acl); onSel(n); }} />
              <span className="gt">{groupTitle(acl)}</span><span className="m">{docs.filter((d) => d.graph).length}/{docs.length} indexed</span>
            </label>
            <div className="corpus-list">
              {docs.map((d) => { const can = readable(d.acl) || ghosts; return (
                <button key={d.name} type="button" className={'corpus-doc' + (can ? '' : ' lock')} title={d.name} onClick={() => onOpenDoc(d.name)}>
                  <span className={'dot' + (d.graph ? ' on' : '')} /><span className="nm">{d.title || d.name}</span>
                  <Badge tone={d.acl.includes('everyone') ? 'ok' : 'warn'} title={d.acl}>{d.acl === 'everyone' ? 'all' : d.acl.replace('group:', '')}</Badge>
                  <span className="m">{!can ? 'no access' : d.graph ? d.facts + ' facts' : '-'}</span>
                </button>); })}
            </div>
          </div>
        ))}
      </div>
      <div className="progress" aria-hidden="true"><i style={{ width: progress + '%' }} /></div>
      <div className="row-actions">
        <Button busy={busy} disabled={!sel.size || !todo} onClick={onIndex} data-tip="Index the documents in the ticked groups. Documents that are already indexed are skipped.">{label}</Button>
        <ConfirmButton icon="trash" confirm="Click again to delete" onConfirm={onReset}>Reset</ConfirmButton>
      </div>
      <p className="xs muted">Indexing runs OpenIE on each document, embeds the facts, and links near-synonym entities.</p>
    </Card>
  );
}
