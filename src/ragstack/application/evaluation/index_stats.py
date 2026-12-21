"""Optional indexing cost and time, reported next to per-query cost and latency.

Graph methods pay LLM tokens and minutes when they index, so a query-only cost hides most of the
bill. Whatever builds an index writes one JSON file with these keys, and `ragstack eval` merges it.
"""

from __future__ import annotations

import json
from pathlib import Path

INDEX_KEYS = ("index_cost_usd", "index_seconds", "index_tokens_in", "index_tokens_out")


def load_index_stats(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    unknown = sorted(set(raw) - set(INDEX_KEYS))
    if unknown:
        raise ValueError(f"unknown index stat(s) {unknown}; allowed: {list(INDEX_KEYS)}")
    stats: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ValueError(f"{key} must be a number of at least 0, got {value!r}")
        stats[key] = float(value)
    return stats


def merge_index_stats(metrics: dict[str, float], stats: dict[str, float] | None) -> None:
    if stats:
        metrics.update(stats)
