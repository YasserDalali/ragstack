import math

from ragstack.domain.ports.graph import SubGraph
from ragstack.domain.services.graph import (
    graph_edges,
    normalize_phrase,
    passage_seeds,
    personalized_pagerank,
    phrase_id,
    phrase_seeds,
)


def test_phrase_identity_ignores_case_and_punctuation_and_is_tenant_scoped():
    assert normalize_phrase("  U.S.A. ") == "u s a"
    assert phrase_id("t", "Radio City") == phrase_id("t", "radio  city!")
    assert phrase_id("t", "Radio City") != phrase_id("other", "Radio City")


def test_ppr_two_nodes_matches_closed_form():
    # a - b, all reset on a, damping d: x_a = (1-d) + d*x_b, x_b = d*x_a  =>  x_a = (1-d)/(1-d*d)
    d = 0.5
    scores = personalized_pagerank([("a", "b", 1.0)], {"a": 1.0}, damping=d)
    assert math.isclose(scores["a"], (1 - d) / (1 - d * d), rel_tol=1e-6)
    assert math.isclose(sum(scores.values()), 1.0, rel_tol=1e-6)


def test_ppr_mass_flows_along_the_chain_and_decays():
    scores = personalized_pagerank([("a", "b", 1.0), ("b", "c", 1.0)], {"a": 1.0})
    assert scores["a"] > scores["b"] > scores["c"] > 0


def test_ppr_edge_weight_steers_mass():
    scores = personalized_pagerank([("a", "b", 3.0), ("a", "c", 1.0)], {"a": 1.0})
    assert scores["b"] > scores["c"]


def test_ppr_keeps_mass_for_a_seed_with_no_edges_and_ignores_empty_reset():
    assert math.isclose(sum(personalized_pagerank([("a", "b", 1.0)], {"z": 1.0}).values()), 1.0, rel_tol=1e-6)
    assert personalized_pagerank([("a", "b", 1.0)], {}) == {}


def test_graph_edges_keep_the_largest_weight_per_pair():
    sub = SubGraph(fact_edges=[("p", "q", 2.0)], synonym_edges=[("q", "p", 0.9)], mentions=[("c1", "p")])
    edges = {(a, b): w for a, b, w in graph_edges(sub)}
    assert edges == {("p", "q"): 2.0, ("c1", "p"): 1.0}


def test_phrase_seeds_dilute_by_visible_chunk_count_and_keep_top_k():
    seeds = phrase_seeds([("a", "b", 0.8), ("a", "c", 0.4)], {"a": 2, "b": 1, "c": 1}, top_k=2)
    assert math.isclose(seeds["a"], 0.6) and math.isclose(seeds["b"], 0.8)
    assert set(seeds) == {"a", "b"}


def test_passage_seeds_are_minmax_scaled_by_weight():
    seeds = passage_seeds({"c1": 0.9, "c2": 0.5}, 0.05)
    assert seeds == {"c1": 0.05, "c2": 0.0}
