"""HippoRAG 2's pure parts: phrase identity and seed weights."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping

_NOT_WORD = re.compile(r"[\W_]+")


def normalize_phrase(text: str) -> str:
    return _NOT_WORD.sub(" ", text.casefold()).strip()


def phrase_id(tenant_id: str, text: str) -> str:
    """Same tenant + same normalised text = same node. Only identity is merged, never the facts."""
    return hashlib.sha1(f"{tenant_id}\0{normalize_phrase(text)}".encode()).hexdigest()[:24]


def _minmax(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    return {k: 1.0 if hi == lo else (v - lo) / (hi - lo) for k, v in scores.items()}


def phrase_seeds(
    facts: Iterable[tuple[str, str, float]], chunks_per_phrase: Mapping[str, int], top_k: int
) -> dict[str, float]:
    """Seed weight per phrase from the kept facts (subject id, object id, score): the mean score of its facts,
    divided by the number of chunks it sits in, as in the reference code. The count is the caller's *visible*
    count. Ties go by id, so a question always gets the same seeds."""
    scores: dict[str, list[float]] = {}
    for s, o, score in facts:
        for p in {s, o}:
            scores.setdefault(p, []).append(score)
    seeds = {p: sum(v) / len(v) / max(1, chunks_per_phrase.get(p, 1)) for p, v in scores.items()}
    return dict(sorted(seeds.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k])


def passage_seeds(dense_scores: Mapping[str, float], weight: float) -> dict[str, float]:
    """Min-max normalised dense score times a small factor, so passages guide but do not drown phrases."""
    return {k: v * weight for k, v in _minmax(dense_scores).items()}
