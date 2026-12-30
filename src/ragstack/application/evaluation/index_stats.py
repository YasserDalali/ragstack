"""Optional indexing cost and time, reported next to per-query cost and latency.

Graph methods pay LLM tokens and minutes when they index, so a query-only cost hides most of the
bill. `ragstack ingest` and `ragstack graph build` add what they spent to one JSON file with these keys, and
`ragstack eval` merges it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ragstack.application.metering import MeteredLLM

INDEX_KEYS = ("index_cost_usd", "index_seconds", "index_tokens_in", "index_tokens_out")


def load_index_stats(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    unknown = sorted(set(raw) - set(INDEX_KEYS))
    if unknown:
        raise ValueError(f"unknown index stat(s) {unknown}; allowed: {list(INDEX_KEYS)}")
    stats: dict[str, float] = {}
    for key, value in raw.items():
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a number of at least 0, got {value!r}")
        stats[key] = float(value)
    return stats


def merge_index_stats(metrics: dict[str, float], stats: dict[str, float] | None) -> None:
    if stats:
        metrics.update(stats)


def add_index_stats(path: Path, llm: MeteredLLM, seconds: float) -> None:
    """Adds one indexing run to the file, so a corpus indexed in several runs reports their sum."""
    spent = (llm.cost_usd, seconds, float(llm.tokens_in), float(llm.tokens_out))
    before = load_index_stats(path) if path.exists() else {}
    total = {key: before.get(key, 0.0) + value for key, value in zip(INDEX_KEYS, spent, strict=True)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(total, indent=2) + "\n", encoding="utf-8")
