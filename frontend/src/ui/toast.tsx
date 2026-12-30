import { createContext, useCallback, useContext, useRef, useState, type ReactNode } from 'react';

type Toast = (message: string) => void;
const Ctx = createContext<Toast>(() => {});
export const useToast = () => useContext(Ctx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [msg, setMsg] = useState('');
  const [on, setOn] = useState(false);
  const timer = useRef(0);
  const toast = useCallback<Toast>((m) => {
    setMsg(m); setOn(true); clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setOn(false), 2600);
  }, []);
  return <Ctx.Provider value={toast}>{children}<div className={'toast' + (on ? ' on' : '')} role="status">{msg}</div></Ctx.Provider>;
}
