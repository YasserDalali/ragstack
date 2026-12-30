import { useCallback, useEffect, useState } from 'react';
import { Icon } from '@/lib/icons';
import { json, post } from '@/lib/api';
import { navigate } from '@/lib/router';
import { plural } from '@/lib/format';
import type { Dataset, Project } from '@/lib/types';
import { AppHeader, Badge, Button, Field, IconButton, Input, Segmented, Sheet, useToast } from '@/ui';
import { SettingsSheet } from '@/features/people';

const NAME = { hybrid: 'Hybrid', graph: 'Graph' } as const;
const status = (p: Project): [string, string] => (p.ready ? ['ok', 'Ready'] : p.needs_graph ? ['warn', 'Needs graph index'] : ['blue', 'Not indexed yet']);

export function HomePage() {
  const toast = useToast();
  const [list, setList] = useState<Project[]>([]);
  const [settings, setSettings] = useState(false);
  const [adding, setAdding] = useState(false);
  const [sure, setSure] = useState('');
  const load = useCallback(() => json<Project[]>('/api/projects').then((l) => setList([...l].sort((a, b) => (+b.example - +a.example) || a.title.localeCompare(b.title)))).catch((e) => toast(e.message)), [toast]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => { if (!sure) return; const t = setTimeout(() => setSure(''), 4000); return () => clearTimeout(t); }, [sure]);

  const remove = async (id: string) => {
    if (sure !== id) return setSure(id);
    try { await json('/api/projects/' + encodeURIComponent(id), { method: 'DELETE' }); toast('Project deleted'); } catch (e) { toast((e as Error).message); }
    setSure(''); load();
  };
  return (
    <div className="page" style={{ height: 'auto', overflow: 'visible', minHeight: '100vh' }}>
      <AppHeader wordmark><IconButton icon="settings" size={22} label="Settings" onClick={() => setSettings(true)} /></AppHeader>
      <main className="home">
        <div className="home-head">
          <div><h1>Projects</h1><p className="lead muted">Each project is built for one retrieval method. Open one to see how it finds answers, and ask as different users.</p></div>
          <Button icon="plus" onClick={() => setAdding(true)}>New project</Button>
        </div>
        <div className="projects" aria-live="polite">
          {list.map((p) => {
            const [tone, label] = status(p);
            return (
              <div className="prow" key={p.id}>
                <button className="project" onClick={() => navigate(`/${p.method}?project=${encodeURIComponent(p.id)}`)}>
                  <span className={'ico m-' + p.method}><Icon name={p.method === 'graph' ? 'share-2' : 'scatter'} size={22} /></span>
                  <div className="grow"><div className="t">{p.title}</div><div className="sm muted">{plural(p.documents, 'document')} · {plural(p.users, 'user')}</div></div>
                  {p.example && <Badge className="lock" title="Built in. It cannot be deleted."><Icon name="lock" size={12} />Example</Badge>}
                  <Badge tone={p.method === 'graph' ? 'graph' : 'blue'}>{NAME[p.method]}</Badge>
                  <Badge tone={tone as 'ok'}>{label}</Badge>
                  <span className="chev"><Icon name="chevron-right" size={20} /></span>
                </button>
                {!p.example && p.source !== 'database' && (
                  <button className={'del' + (sure === p.id ? ' sure' : '')} aria-label={`Delete ${p.title}`} title="Delete project" onClick={() => remove(p.id)}>
                    {sure === p.id ? 'Delete everything?' : <Icon name="trash" size={18} />}
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </main>
      <NewProject open={adding} onClose={() => setAdding(false)} />
      <SettingsSheet open={settings} onClose={() => setSettings(false)} />
    </div>
  );
}

function NewProject({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [source, setSource] = useState<'dataset' | 'folder'>('dataset');
  const [dataset, setDataset] = useState('');
  const [method, setMethod] = useState<'hybrid' | 'graph'>('hybrid');
  const [title, setTitle] = useState(''); const [typed, setTyped] = useState(false);
  const [folder, setFolder] = useState(''); const [error, setError] = useState(''); const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!open) return; setError('');
    if (!datasets.length) json<Dataset[]>('/api/datasets').then((d) => { setDatasets(d); if (d[0]) pick(d[0]); }).catch(() => {});
  }, [open]);
  const pick = (d: Dataset) => { setDataset(d.id); if (!typed) setTitle(d.title); setMethod(d.method); };
  const create = async () => {
    setBusy(true);
    try { const r = await post('/api/projects', { source, dataset, method, folder: folder.trim(), title: title.trim() }); navigate(`/${method}?project=${encodeURIComponent(r.id)}`); }
    catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  return (
    <Sheet open={open} onClose={onClose} title="New project" action={<Button tone="ghost" small onClick={onClose}>Cancel</Button>}
      footer={<Button onClick={create} busy={busy}>Create project</Button>}>
      <div className="card pad">
        <Field label="Name"><Input value={title} placeholder="Support articles" autoComplete="off" onChange={(e) => { setTitle(e.target.value); setTyped(true); }} /></Field>
        <div className="field">Documents
          <Segmented label="Source" value={source} onChange={setSource} items={[{ key: 'dataset', label: 'A sample dataset' }, { key: 'folder', label: 'My folder' }]} />
        </div>
        {source === 'dataset' && (
          <div className="datasets" role="radiogroup" aria-label="Sample dataset">
            {datasets.map((d) => (
              <button key={d.id} className="ds" role="radio" aria-checked={dataset === d.id} onClick={() => pick(d)}>
                <span className="ico"><Icon name="database" size={18} /></span>
                <span><b>{d.title}</b><div className="sm muted">{d.blurb} · {d.documents} documents</div></span>
              </button>
            ))}
          </div>
        )}
        {source === 'folder' && <Field label="Folder on this machine"><Input value={folder} placeholder="/path/to/documents" spellCheck={false} onChange={(e) => setFolder(e.target.value)} /></Field>}
        <p className="sm muted">{source === 'folder' ? 'A folder of .md or .txt files. Everyone can read them. Add a manifest.json to give documents access groups.' : 'Passages arrive in four access groups with five test users, so you can see what each one is allowed to read.'}</p>
      </div>
      <div className="field" style={{ gap: 10 }}>Retrieval method
        <div className="opts" role="radiogroup" aria-label="Retrieval method">
          <button className="opt" role="radio" aria-checked={method === 'hybrid'} onClick={() => setMethod('hybrid')}><b><Badge tone="blue">Hybrid</Badge></b><span className="sm muted">Meaning plus keywords. Quick to index, shown on a 2D map.</span></button>
          <button className="opt" role="radio" aria-checked={method === 'graph'} onClick={() => setMethod('graph')}><b><Badge tone="graph">Graph</Badge></b><span className="sm muted">Entities and relationships for multi-hop questions. Reads every document with an LLM.</span></button>
        </div>
      </div>
      {error && <div className="form-error" role="alert">{error}</div>}
    </Sheet>
  );
}
