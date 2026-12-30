import { useSyncExternalStore, type AnchorHTMLAttributes, type MouseEvent } from 'react';

const EVENT = 'rs:navigate';
const subscribe = (cb: () => void) => { addEventListener('popstate', cb); addEventListener(EVENT, cb); return () => { removeEventListener('popstate', cb); removeEventListener(EVENT, cb); }; };
/** The page address, path and query. Pages remount when it changes, so they may read the project at load. */
export const useAddress = () => useSyncExternalStore(subscribe, () => location.pathname + location.search);

export function navigate(to: string) { history.pushState(null, '', to); dispatchEvent(new Event(EVENT)); scrollTo(0, 0); }

export function Link({ to, onClick, ...p }: { to: string } & AnchorHTMLAttributes<HTMLAnchorElement>) {
  return <a href={to} {...p} onClick={(e: MouseEvent<HTMLAnchorElement>) => {
    onClick?.(e);
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault(); navigate(to);
  }} />;
}
