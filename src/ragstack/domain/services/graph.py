"""HippoRAG 2's pure parts: phrase identity, seed weights and Personalized PageRank."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping

from ragstack.domain.ports.graph import SubGraph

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
    """Seed weight per phrase from the kept facts (subject id, object id, score). A phrase that sits in
    many visible chunks is diluted, as in the reference code. The count is the caller's *visible* count."""
    seeds: dict[str, float] = {}
    for s, o, score in facts:
        for p in {s, o}:
            seeds[p] = seeds.get(p, 0.0) + score / max(1, chunks_per_phrase.get(p, 1))
    return dict(sorted(seeds.items(), key=lambda kv: kv[1], reverse=True)[:top_k])


def passage_seeds(dense_scores: Mapping[str, float], weight: float) -> dict[str, float]:
    """Min-max normalised dense score times a small factor, so passages guide but do not drown phrases."""
    return {k: v * weight for k, v in _minmax(dense_scores).items()}


def graph_edges(sub: SubGraph) -> list[tuple[str, str, float]]:
    """One undirected edge per node pair. Fact weight = visible facts, passage edge = 1, synonym = cosine;
    a pair seen several ways keeps its largest weight."""
    best: dict[tuple[str, str], float] = {}
    for a, b, w in [*sub.fact_edges, *sub.synonym_edges, *((c, p, 1.0) for c, p in sub.mentions)]:
        if a != b:
            key = (a, b) if a < b else (b, a)
            best[key] = max(best.get(key, 0.0), w)
    return [(a, b, w) for (a, b), w in best.items()]


def personalized_pagerank(
    edges: Iterable[tuple[str, str, float]],
    reset: Mapping[str, float],
    damping: float = 0.5,
    iterations: int = 100,
    tolerance: float = 1e-9,
) -> dict[str, float]:
    """Undirected weighted PPR by power iteration. `damping` is the chance to follow an edge, as in igraph
    and the paper (0.5); the rest returns to the reset distribution. Mass at a node with no edges goes
    back to the reset distribution too."""
    adj: dict[str, list[tuple[str, float]]] = {}
    for a, b, w in edges:
        if w > 0:
            adj.setdefault(a, []).append((b, w))
            adj.setdefault(b, []).append((a, w))
    total = sum(v for v in reset.values() if v > 0)
    if total <= 0:
        return {}
    r = {k: v / total for k, v in reset.items() if v > 0}
    out = {n: sum(w for _, w in nbrs) for n, nbrs in adj.items()}
    x = dict(r)
    for _ in range(iterations):
        new = {k: (1 - damping) * v for k, v in r.items()}
        lost = 0.0
        for n, mass in x.items():
            if n in adj:
                share = damping * mass / out[n]
                for m, w in adj[n]:
                    new[m] = new.get(m, 0.0) + share * w
            else:
                lost += damping * mass
        for k, v in r.items():
            new[k] = new.get(k, 0.0) + lost * v
        delta = sum(abs(new.get(k, 0.0) - x.get(k, 0.0)) for k in new.keys() | x.keys())
        x = new
        if delta < tolerance:
            break
    return x
