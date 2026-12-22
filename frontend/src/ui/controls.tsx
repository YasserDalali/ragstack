import { useEffect, useRef, useState, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode, type TextareaHTMLAttributes } from 'react';
import { Icon, type IconName } from '@/lib/icons';

const cx = (...a: (string | false | null | undefined)[]) => a.filter(Boolean).join(' ');
export { cx };

export function Spinner() { return <span className="spin" role="status" aria-label="Loading" />; }

type Tone = 'primary' | 'secondary' | 'ghost' | 'danger';
interface BtnProps extends ButtonHTMLAttributes<HTMLButtonElement> { tone?: Tone; small?: boolean; icon?: IconName; busy?: boolean }
/** Capsule button. One filled primary per view; everything else is secondary or ghost. */
export function Button({ tone = 'primary', small, icon, busy, className, children, disabled, ...p }: BtnProps) {
  return (
    <button type="button" className={cx('btn', tone !== 'primary' && tone, small && 'sm', className)} disabled={disabled || busy} {...p}>
      {busy ? <Spinner /> : icon && <Icon name={icon} size={small ? 14 : 16} />}{children}
    </button>
  );
}

interface IconBtnProps extends ButtonHTMLAttributes<HTMLButtonElement> { icon: IconName; label: string; size?: number; pressed?: boolean }
/** Quiet toolbar button: an icon, no chrome until hover. */
export function IconButton({ icon, label, size = 17, pressed, className, ...p }: IconBtnProps) {
  return <button type="button" className={cx('tbtn', className)} aria-label={label} title={label} aria-pressed={pressed} {...p}><Icon name={icon} size={size} /></button>;
}

export function Badge({ tone, children, title, className }: { tone?: 'ok' | 'warn' | 'blue' | 'graph' | 'red'; children: ReactNode; title?: string; className?: string }) {
  return <span className={cx('badge', tone, className)} title={title}>{children}</span>;
}

export function Switch({ checked, onChange, children, title }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode; title?: string }) {
  return <label className="switch" title={title}><input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />{children}</label>;
}

export function Field({ label, children, hidden }: { label: string; children: ReactNode; hidden?: boolean }) {
  return <label className="field" hidden={hidden}>{label}{children}</label>;
}
export const Input = (p: InputHTMLAttributes<HTMLInputElement>) => <input {...p} className={cx('input', p.className)} />;
export const Textarea = (p: TextareaHTMLAttributes<HTMLTextAreaElement>) => <textarea {...p} className={cx('input', p.className)} />;
export const Select = (p: React.SelectHTMLAttributes<HTMLSelectElement>) => <select {...p} className={cx('input select', p.className)} />;

export interface SegItem<K extends string> { key: K; label: string; icon?: IconName; badge?: ReactNode; title?: string }
/** Segmented control. With `collapse`, only the selected segment keeps its label when the container is narrow. */
export function Segmented<K extends string>({ items, value, onChange, label, collapse }: { items: SegItem<K>[]; value: K; onChange: (k: K) => void; label: string; collapse?: boolean }) {
  return (
    <div className={cx('seg', collapse && 'collapse')} role="tablist" aria-label={label}>
      {items.map((it) => (
        <button key={it.key} type="button" role="tab" aria-selected={it.key === value} title={it.title} onClick={() => onChange(it.key)}>
          {it.icon && <Icon name={it.icon} size={15} />}<span className="lab">{it.label}</span>{it.badge}
        </button>
      ))}
    </div>
  );
}

/** A glass capsule holding related controls, like a macOS toolbar group. */
export function Group({ children, vertical, className, label }: { children: ReactNode; vertical?: boolean; className?: string; label: string }) {
  return <div className={cx('group', vertical && 'v', className)} role="group" aria-label={label}>{children}</div>;
}
export function GroupButton({ icon, label, size = 17, ...p }: { icon: IconName; label: string; size?: number } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return <button type="button" aria-label={label} title={p.title ?? label} {...p}><Icon name={icon} size={size} /></button>;
}
export function GroupToggle({ icon, label, checked, onChange, size = 17, title }: { icon: IconName; label: string; checked: boolean; onChange: (v: boolean) => void; size?: number; title?: string }) {
  return <label aria-label={label} title={title ?? label}><input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} /><Icon name={icon} size={size} /></label>;
}

/** Two-step destructive button: the first click asks, the second one acts. Resets itself after a few seconds. */
export function ConfirmButton({ children, confirm, onConfirm, icon, small, tone = 'danger' }: { children: ReactNode; confirm: ReactNode; onConfirm: () => void; icon?: IconName; small?: boolean; tone?: Tone }) {
  const [armed, setArmed] = useState(false);
  const t = useRef(0);
  useEffect(() => () => clearTimeout(t.current), []);
  return (
    <Button tone={armed ? 'primary' : tone} small={small} icon={armed ? undefined : icon} className={armed ? 'armed' : undefined}
      onClick={() => { if (armed) { clearTimeout(t.current); setArmed(false); onConfirm(); } else { setArmed(true); t.current = window.setTimeout(() => setArmed(false), 3500); } }}>
      {armed ? confirm : children}
    </Button>
  );
}
