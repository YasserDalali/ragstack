"""The numpy walk against a plain dictionary version of the same algorithm: slow, but easy to check."""

import math
import random
from collections.abc import Iterable, Mapping

import pytest

from ragstack.application.retrieval.pagerank import rank_nodes
from ragstack.domain.ports import SubGraph


def graph_edges(sub: SubGraph) -> list[tuple[str, str, float]]:
    """One undirected edge per node pair, with the largest weight the pair is seen with."""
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


def same(sub: SubGraph, reset: dict[str, float], damping: float) -> bool:
    slow = {k: v for k, v in personalized_pagerank(graph_edges(sub), reset, damping).items() if v > 0}
    fast = rank_nodes(sub, reset, damping)
    return slow.keys() == fast.keys() and all(
        math.isclose(slow[k], fast[k], rel_tol=1e-9, abs_tol=1e-12) for k in slow
    )


def random_case(rng: random.Random) -> tuple[SubGraph, dict[str, float], float]:
    """Few phrases for the number of edges, so repeated pairs, self-loops and islands all come up."""
    phrases = [f"p{i}" for i in range(rng.randint(1, 15))]
    chunks = [f"c{i}" for i in range(rng.randint(1, 10))]

    def edges(n: int, weights: list[float]) -> list[tuple[str, str, float]]:
        return [(rng.choice(phrases), rng.choice(phrases), rng.choice(weights)) for _ in range(n)]

    sub = SubGraph(
        fact_edges=edges(rng.randint(0, 20), [1.0, 1.0, 2.0, 5.0, 0.0]),
        synonym_edges=edges(rng.randint(0, 10), [0.8, 0.93, 1.0]),
        mentions=[(rng.choice(chunks), rng.choice(phrases)) for _ in range(rng.randint(0, 20))],
    )
    pool = [*phrases, *chunks, "alone"]
    reset = {rng.choice(pool): rng.choice([0.0, 0.05, 0.5, 1.0, 3.0]) for _ in range(rng.randint(0, 6))}
    return sub, reset, rng.choice([0.15, 0.5, 0.85])


@pytest.mark.parametrize("seed", range(20))
def test_scores_match_the_plain_version_on_random_graphs(seed):
    rng = random.Random(seed)
    for _ in range(100):
        assert same(*random_case(rng))


def test_two_nodes_match_the_closed_form():
    # a - b, all reset on a, damping d: x_a = (1-d) + d*x_b, x_b = d*x_a  =>  x_a = (1-d)/(1-d*d)
    d = 0.5
    scores = rank_nodes(SubGraph(fact_edges=[("a", "b", 1.0)]), {"a": 1.0}, damping=d)
    assert math.isclose(scores["a"], (1 - d) / (1 - d * d), rel_tol=1e-6)
    assert math.isclose(sum(scores.values()), 1.0, rel_tol=1e-6)


def test_mass_decays_along_a_chain_and_never_reaches_another_island():
    sub = SubGraph(fact_edges=[("a", "b", 1.0), ("b", "c", 1.0), ("x", "y", 1.0)])
    scores = rank_nodes(sub, {"a": 1.0})
    assert scores["a"] > scores["b"] > scores["c"] > 0
    assert scores.keys() == {"a", "b", "c"}


def test_edge_weight_steers_mass_and_a_pair_counts_once_with_its_largest_weight():
    sub = SubGraph(fact_edges=[("a", "b", 3.0), ("a", "c", 1.0)], synonym_edges=[("b", "a", 0.9)])
    scores = rank_nodes(sub, {"a": 1.0})
    assert math.isclose(scores["b"], 3 * scores["c"], rel_tol=1e-6)


def test_a_seed_with_no_edges_keeps_its_mass_and_an_empty_reset_gives_nothing():
    assert rank_nodes(SubGraph(fact_edges=[("a", "b", 1.0)]), {"z": 1.0}) == {"z": 1.0}
    assert rank_nodes(SubGraph(), {"z": 2.0}) == {"z": 1.0}
    assert rank_nodes(SubGraph(fact_edges=[("a", "b", 1.0)]), {"a": 0.0}) == {}
