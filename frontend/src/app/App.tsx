import { useEffect } from 'react';
import { useAddress } from '@/lib/router';
import { ToastProvider } from '@/ui';
import { useTooltips } from './tooltips';
import { HomePage } from '@/pages/Home';
import { HybridPage } from '@/pages/hybrid/Hybrid';
import { GraphPage } from '@/pages/graph/Graph';

const TITLES: Record<string, string> = { '/': 'RagStack', '/hybrid': 'Hybrid retrieval · RagStack', '/graph': 'HippoRAG 2 lab · RagStack' };

export function App() {
  const address = useAddress();
  const path = address.split('?')[0].replace(/\/$/, '') || '/';
  useTooltips();
  useEffect(() => { document.title = TITLES[path] ?? 'RagStack'; }, [path]);
  // The key remounts a page when the path or project changes, so each page loads fresh and reads its project once.
  const page = path === '/hybrid' ? <HybridPage key={address} /> : path === '/graph' ? <GraphPage key={address} /> : <HomePage key={address} />;
  return <ToastProvider>{page}</ToastProvider>;
}
