import math

import pytest

from ragstack.application.evaluation.metrics import (
    exact_match,
    leak_rate,
    mrr,
    ndcg_at_k,
    recall_at_k,
    refusal_correct,
    token_f1,
)


def test_rank_metrics():
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 2) == 0.5
    assert mrr(["x", "b"], {"b"}) == 0.5
    assert ndcg_at_k(["b"], {"b"}, 5) == 1.0
    assert 0 < ndcg_at_k(["x", "b"], {"b"}, 5) < 1
    assert math.isnan(recall_at_k(["a"], set(), 3))


def test_safety_metrics():
    assert leak_rate(["d1", "d2", "d1"], {"d1"}) == 2 / 3
    assert leak_rate([], {"d1"}) == 0.0
    assert refusal_correct(True, True) == 1.0 and refusal_correct(False, True) == 0.0


def test_answer_metrics():
    assert exact_match("The Paris.", "paris") == 1.0
    assert exact_match("Paris, France", "paris") == 0.0
    assert token_f1("Paris is the capital of France", "Paris is the capital") == pytest.approx(0.75)
    assert token_f1("Lyon", "Paris") == 0.0
    assert math.isnan(token_f1("", "Paris"))
