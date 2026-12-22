import { useEffect, useRef } from 'react';
import { GraphEngine, type Callbacks } from '@/lib/graph/engine';

/** The SVG the engine draws into. React renders only this shell; the engine owns what is inside. */
export function GraphCanvas({ onEngine, callbacks }: { onEngine: (e: GraphEngine | null) => void; callbacks: Callbacks }) {
  const svg = useRef<SVGSVGElement>(null);
  const cb = useRef(callbacks); cb.current = callbacks;
  useEffect(() => {
    const el = svg.current!;
    const engine = new GraphEngine(el, { onHover: (h, x, y) => cb.current.onHover(h, x, y), onManual: () => cb.current.onManual() });
    const ro = new ResizeObserver(() => engine.resize()); ro.observe(el);
    onEngine(engine);
    return () => { ro.disconnect(); engine.destroy(); onEngine(null); };
  }, [onEngine]);
  return <svg ref={svg} className="gcanvas" role="img" aria-label="Graph of entities and documents"><g className="g-viewport"><g className="g-edges" /><g className="g-nodes" /></g></svg>;
}
