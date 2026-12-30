import { useEffect, useState } from 'react';
import { currentProject, json } from './api';
import type { Project } from './types';

/** The project's display name for the header. Until it loads (or for the default project) the id stands in. */
export function useProjectTitle(fallback: string): string {
  const id = currentProject();
  const [title, setTitle] = useState(id || fallback);
  useEffect(() => { if (id) json<Project[]>('/api/projects').then((l) => setTitle(l.find((p) => p.id === id)?.title ?? id)).catch(() => {}); }, [id]);
  return title;
}
