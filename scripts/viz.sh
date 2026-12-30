#!/usr/bin/env bash
# One entry point for the retrieval lab: set up, build the React UI, check, and run.
#
#   scripts/viz.sh            build the UI if it is missing or out of date, then run the lab   (default)
#   scripts/viz.sh build      install frontend dependencies and build the UI
#   scripts/viz.sh dev        run the lab API and the UI with hot reload (UI on :5173)
#   scripts/viz.sh check      lint, type-check and test both the Python and the UI code
#   scripts/viz.sh help
#
# PORT=8090 picks the lab's port (default 8090).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB="$ROOT/src/ragstack/interfaces/viz/web"
PORT="${PORT:-8090}"
cd "$ROOT"

need() { command -v "$1" >/dev/null 2>&1 || { echo "error: '$1' is not installed. $2" >&2; exit 1; }; }

usage() { sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

install_python() { need uv "Install it from https://docs.astral.sh/uv/"; uv sync --all-extras; }

install_ui() {
  need node "Install Node 20 or newer."; need npm "It ships with Node."
  # Reinstall only when the lockfile changed since the last install.
  if [ ! -d frontend/node_modules ] || [ frontend/package-lock.json -nt frontend/node_modules ]; then
    (cd frontend && npm ci --no-audit --no-fund && touch node_modules)
  fi
}

build_ui() { install_ui; (cd frontend && npm run build); }

# The build is stale when any UI source file is newer than the built index.html.
ui_is_stale() {
  [ -f "$WEB/index.html" ] || return 0
  [ -n "$(find frontend/src frontend/public frontend/index.html frontend/package.json frontend/vite.config.ts -newer "$WEB/index.html" -print -quit)" ]
}

run_lab() { need uv "Install it from https://docs.astral.sh/uv/"; echo "RagStack lab: http://localhost:$PORT"; exec uv run ragstack viz --port "$PORT"; }

case "${1:-run}" in
  run)
    install_python
    if ui_is_stale; then build_ui; else echo "UI build is up to date."; fi
    run_lab ;;
  build) build_ui ;;
  dev)
    install_ui
    # The API on $PORT, the UI on 5173 with /api proxied to it. Ctrl-C stops both.
    uv run ragstack viz --port "$PORT" & api=$!
    trap 'kill "$api" 2>/dev/null || true' EXIT INT TERM
    (cd frontend && RAGSTACK_VIZ="http://127.0.0.1:$PORT" npm run dev) ;;
  check)
    install_python; install_ui
    uv run ruff check src tests
    uv run mypy
    uv run pytest -q tests/integration/test_lab.py tests/integration/test_hybrid_lab.py tests/unit/test_viz_guard.py
    (cd frontend && npm run typecheck && npm test) ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
