import { useEffect } from 'react';

/** Any element with data-tip gets a glass tooltip after a short hover or on keyboard focus. One listener for the whole app. */
export function useTooltips() {
  useEffect(() => {
    const tt = document.createElement('div'); tt.className = 'tooltip glass'; document.body.appendChild(tt);
    let timer = 0; let cur: HTMLElement | null = null;
    const hide = () => { clearTimeout(timer); cur = null; tt.style.display = 'none'; };
    const arm = (t: HTMLElement | null) => {
      if (t === cur) return; hide(); if (!t) return; cur = t;
      timer = window.setTimeout(() => {
        tt.textContent = t.dataset.tip ?? ''; tt.style.display = 'block';
        const r = t.getBoundingClientRect(), w = tt.offsetWidth, h = tt.offsetHeight;
        let y = r.bottom + 8; if (y + h > innerHeight - 8) y = r.top - h - 8;
        tt.style.left = Math.min(Math.max(8, r.left), innerWidth - w - 8) + 'px'; tt.style.top = Math.max(8, y) + 'px';
      }, 350);
    };
    const host = (e: Event) => ((e.target as HTMLElement)?.closest?.('[data-tip]') as HTMLElement | null);
    const over = (e: Event) => arm(host(e)), focus = (e: Event) => arm(host(e));
    document.addEventListener('mouseover', over); document.addEventListener('focusin', focus); document.addEventListener('focusout', hide);
    document.addEventListener('mousedown', hide); document.addEventListener('scroll', hide, true);
    return () => { hide(); tt.remove(); document.removeEventListener('mouseover', over); document.removeEventListener('focusin', focus); document.removeEventListener('focusout', hide); document.removeEventListener('mousedown', hide); document.removeEventListener('scroll', hide, true); };
  }, []);
}
