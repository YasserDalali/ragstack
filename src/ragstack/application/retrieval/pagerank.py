"""Personalized PageRank over one user's visible subgraph, with numpy.

The graph is loaded per query and never kept: a score computed for one user must not reach another."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import chain

import numpy as np

from ragstack.domain.ports import SubGraph


def rank_nodes(
    sub: SubGraph,
    reset: Mapping[str, float],
    damping: float = 0.5,
    iterations: int = 100,
    tolerance: float = 1e-9,
) -> dict[str, float]:
    """Score of every node the walk reaches; a node it cannot reach is absent, not 0.

    `damping` is the chance to follow an edge, as in igraph and the paper (0.5). The rest, and the mass of
    nodes with no edges, returns to the reset distribution. A pair linked in several ways counts once, with
    its largest weight."""
    seeds = {k: v for k, v in reset.items() if v > 0}
    if not seeds:
        return {}
    links = [*sub.fact_edges, *sub.synonym_edges]
    ends = [a for a, _, _ in links], [b for _, b, _ in links]
    names = list(chain(ends[0], (c for c, _ in sub.mentions), ends[1], (p for _, p in sub.mentions), seeds))
    ids = {name: i for i, name in enumerate(dict.fromkeys(names))}
    n, m = len(ids), len(links) + len(sub.mentions)
    at = np.fromiter(map(ids.__getitem__, names), dtype=np.int64, count=len(names))
    weight = np.ones(m)
    weight[: len(links)] = [w for _, _, w in links]

    a, b = np.minimum(at[:m], at[m : 2 * m]), np.maximum(at[:m], at[m : 2 * m])
    real = (a != b) & (weight > 0)
    pair, weight = (a * n + b)[real], weight[real]
    order = np.argsort(pair, kind="stable")
    pair, weight = pair[order], weight[order]
    first = np.flatnonzero(np.diff(pair, prepend=-1))
    if len(first):
        pair, weight = pair[first], np.maximum.reduceat(weight, first)
    source = np.concatenate([pair // n, pair % n])
    target = np.concatenate([pair % n, pair // n])
    weight = np.concatenate([weight, weight])

    r = np.zeros(n)
    r[at[2 * m :]] = list(seeds.values())
    r /= r.sum()
    out = np.bincount(source, weight, n)
    linked = out > 0
    follow = weight / out[source]  # share of a node's mass that each edge carries
    x = r
    for _ in range(iterations):
        lost = damping * x[~linked].sum()
        new = np.bincount(target, x[source] * follow, n) * damping + (1 - damping + lost) * r
        delta = np.abs(new - x).sum()
        x = new
        if delta < tolerance:
            break
    return {name: score for name, score in zip(ids, x.tolist(), strict=True) if score > 0}
