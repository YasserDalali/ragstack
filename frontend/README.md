# RagStack lab UI

React + TypeScript (Vite). `ragstack viz` serves the build; the API is unchanged (`/api/*`).

```bash
make web          # build into src/ragstack/interfaces/viz/web
make web-dev      # hot reload on :5173, proxying /api to `ragstack viz` on :8090 (RAGSTACK_VIZ=... to change)
npm test          # unit tests for the pure helpers, on Node's own test runner (needs Node 22.18 or newer)
```

## Layout

| Folder | What lives there | Rule |
| --- | --- | --- |
| `src/ui` | Buttons, cards, groups, segmented control, bars, sheet, dialog, panels, header | No retrieval words. Written once, styled in `styles/ui.css` |
| `src/features` | Header, stage furniture, ask card, results panel, step section, ranked row, answer, audit, metrics, user picker, settings | Shared by **both** lab pages. A page supplies data and never styles anything |
| `src/pages` | `Home`, `hybrid/`, `graph/` | Page-only logic: the map, the force-directed graph, the corpus panel, the index log |
| `src/lib` | API client, SSE helper, router, icons, formatters, the graph engine | No React in the engine |

Adding a retrieval step to a lab means producing a `StepSection` with `RankedRow`s and a chip for the `Stepper`.
If a page needs a new look, add it to `ui` or `features` so the other page gets it too.
