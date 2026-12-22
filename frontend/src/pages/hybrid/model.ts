import type { Ev } from '@/lib/types';

export const STEPS = [['embed', 'Embed'], ['sparse', 'Keyword'], ['dense', 'Dense'], ['fuse', 'Fuse'], ['rerank', 'Rerank'], ['result', 'Result']] as const;
export const ICON = { embed: 'sparkles', sparse: 'text-search', dense: 'target', fuse: 'git-merge', rerank: 'arrow-up-down', result: 'file-text' } as const;
export const COLOR = { embed: '#8E8E93', sparse: '#FF8D28', dense: '#0088FF', fuse: '#CB30E0', rerank: '#6155F5', result: '#34C759' } as const;
export type StepKey = (typeof STEPS)[number][0];
export type Tab = 'steps' | 'answer' | 'metrics' | 'audit';
export interface Run { user: string; q: string; ev: Ev }
