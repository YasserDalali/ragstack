import math

from ragstack.domain.services.graph import (
    normalize_phrase,
    passage_seeds,
    phrase_id,
    phrase_seeds,
)


def test_phrase_identity_ignores_case_and_punctuation_and_is_tenant_scoped():
    assert normalize_phrase("  U.S.A. ") == "u s a"
    assert phrase_id("t", "Radio City") == phrase_id("t", "radio  city!")
    assert phrase_id("t", "Radio City") != phrase_id("other", "Radio City")


def test_a_phrase_of_symbols_only_has_no_identity():
    assert normalize_phrase("$ -- _") == ""  # OpenIE drops these, or they would all be one node


def test_phrase_seeds_dilute_by_visible_chunk_count_and_keep_top_k():
    seeds = phrase_seeds([("a", "b", 0.8), ("a", "c", 0.2)], {"a": 2, "b": 1, "c": 1}, top_k=2)
    assert seeds.keys() == {"a", "b"}  # the mean of a's facts, halved for its two chunks: 0.25, above c's 0.2
    assert math.isclose(seeds["a"], 0.25) and math.isclose(seeds["b"], 0.8)


def test_phrase_seeds_break_ties_by_id():
    facts = [("d", "c", 0.5), ("b", "a", 0.5)]
    assert list(phrase_seeds(facts, {}, top_k=3)) == ["a", "b", "c"]


def test_passage_seeds_are_minmax_scaled_by_weight():
    seeds = passage_seeds({"c1": 0.9, "c2": 0.5}, 0.05)
    assert seeds == {"c1": 0.05, "c2": 0.0}
