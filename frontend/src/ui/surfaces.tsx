import { useEffect, useRef, type CSSProperties, type ReactNode } from 'react';
import { Icon, type IconName } from '@/lib/icons';
import { cx } from './controls';

export function Card({ children, glass, className, style, ...p }: { children: ReactNode; glass?: boolean; className?: string; style?: CSSProperties } & React.HTMLAttributes<HTMLElement>) {
  return <section {...p} className={cx('card', glass && 'glass', className)} style={style}>{children}</section>;
}

/** A coloured rounded square carrying an icon. The same tile marks a step, a section and a corpus group. */
export function IconTile({ icon, color, size = 30 }: { icon: IconName; color: string; size?: number }) {
  return <span className="tile" style={{ background: color, width: size, height: size, borderRadius: Math.round(size * 0.3) }}><Icon name={icon} size={Math.round(size * 0.55)} /></span>;
}

/** The slim bar used under every ranked row and metric. `parts` draws a stacked bar. */
export function Bar({ value, max, color = 'var(--blue)', parts, title }: { value?: number; max?: number; color?: string; parts?: { pct: number; color: string }[]; title?: string }) {
  return (
    <span className="hbar" title={title}>
      {parts ? parts.map((p, i) => <i key={i} style={{ width: p.pct + '%', background: p.color }} />)
        : <i style={{ width: (max ? Math.max(3, ((value ?? 0) / max) * 100) : 0) + '%', background: color }} />}
    </span>
  );
}

export function Empty({ children, icon }: { children: ReactNode; icon?: IconName }) {
  return <div className="empty-note">{icon && <Icon name={icon} size={22} />}<span>{children}</span></div>;
}

export function Tag({ children, color, bg, icon, title }: { children: ReactNode; color?: string; bg?: string; icon?: IconName; title?: string }) {
  return <span className="tag" title={title} style={{ color, background: bg }}>{icon && <Icon name={icon} size={13} />}{children}</span>;
}

export function Kpi({ value, label }: { value: ReactNode; label: string }) {
  return <div className="kpi"><b>{value}</b><span>{label}</span></div>;
}

export function SectionTitle({ icon, color, children, right }: { icon?: IconName; color?: string; children: ReactNode; right?: ReactNode }) {
  return <h3 className="sect-title">{icon && color && <IconTile icon={icon} color={color} size={22} />}<span>{children}</span>{right && <span className="right">{right}</span>}</h3>;
}

export function Scrim({ on, onClose, z = 40 }: { on: boolean; onClose: () => void; z?: number }) {
  return <div className={cx('scrim', on && 'on')} style={{ zIndex: z }} onMouseDown={onClose} aria-hidden="true" />;
}

/** Closes on Escape and gives focus to the first control while open. */
function useModal(open: boolean, onClose: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const prev = document.activeElement as HTMLElement | null;
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose(); } };
    document.addEventListener('keydown', key);
    ref.current?.querySelector<HTMLElement>('[data-autofocus],button,input')?.focus();
    return () => { document.removeEventListener('keydown', key); prev?.focus?.(); };
  }, [open, onClose]);
  return ref;
}

/** Floating glass sheet that slides in from the right. */
export function Sheet({ open, onClose, title, action, children, footer }: { open: boolean; onClose: () => void; title: string; action?: ReactNode; children: ReactNode; footer?: ReactNode }) {
  const ref = useModal(open, onClose);
  return (
    <>
      <Scrim on={open} onClose={onClose} />
      <aside ref={ref} className={cx('sheet', open && 'on')} role="dialog" aria-label={title} aria-hidden={!open}>
        <header><span>{title}</span>{action}</header>
        <div className="body">{children}</div>
        {footer && <div className="foot">{footer}</div>}
      </aside>
    </>
  );
}

/** Centred glass dialog. */
export function Dialog({ open, onClose, title, subtitle, children, footer, wide }: { open: boolean; onClose: () => void; title: string; subtitle?: ReactNode; children: ReactNode; footer?: ReactNode; wide?: boolean }) {
  const ref = useModal(open, onClose);
  if (!open) return null;
  return (
    <div className="dlg-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div ref={ref} className={cx('dlg glass', wide && 'wide')} role="dialog" aria-modal="true" aria-label={title}>
        <header><h2>{title}</h2>{subtitle}</header>
        <div className="body">{children}</div>
        {footer && <footer>{footer}</footer>}
      </div>
    </div>
  );
}
