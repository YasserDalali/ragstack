export interface User { id: string; groups: string[]; direct: number }
export interface DocInfo { name: string; title: string; acl: string; text?: string }
export interface Question { text: string; note?: string; goal?: string; as?: string; for?: string[] }
export interface DocState { name: string; title?: string; acl: string; indexed?: boolean; graph?: boolean; facts: number }
export interface IndexState {
  documents: number; facts: number; phrases: number; synonyms: number; users: number; chunks?: number; docs: DocState[];
}
export interface Sample { docs: DocInfo[]; users: User[]; questions?: Question[]; state: IndexState }
export interface Project { id: string; title: string; source: string; method: 'hybrid' | 'graph'; example: boolean; ready: boolean; needs_graph: boolean; documents: number; users: number }
export interface Dataset { id: string; title: string; blurb: string; method: 'hybrid' | 'graph'; documents: number }
/** Server events carry a lot of per-step detail; the pages read only the fields they show. */
export type Ev = Record<string, any>;
export interface Check { name: string; why: string; count: number; leaked: string[] }
