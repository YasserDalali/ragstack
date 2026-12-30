import json

import pytest

from ragstack.application.evaluation import comparison_table
from ragstack.application.evaluation.index_stats import (
    INDEX_KEYS,
    add_index_stats,
    load_index_stats,
    merge_index_stats,
)
from ragstack.application.metering import MeteredLLM
from ragstack.domain.models import EvalRun
from ragstack.infrastructure.llm.scripted import ScriptedLLM


def _write(tmp_path, data):
    p = tmp_path / "stats.json"
    p.write_text(json.dumps(data))
    return p


def test_load_valid_stats(tmp_path):
    stats = load_index_stats(
        _write(tmp_path, {"index_cost_usd": 1.5, "index_seconds": 90, "index_tokens_in": 1000})
    )
    assert stats == {"index_cost_usd": 1.5, "index_seconds": 90.0, "index_tokens_in": 1000.0}
    assert all(isinstance(v, float) for v in stats.values())


def test_load_rejects_unknown_key(tmp_path):
    with pytest.raises(ValueError, match="unknown index stat"):
        load_index_stats(_write(tmp_path, {"cost": 1}))


@pytest.mark.parametrize("bad", [-1, "3", True, None, float("nan"), float("inf")])
def test_load_rejects_bad_values(tmp_path, bad):
    with pytest.raises(ValueError, match="index_seconds"):
        load_index_stats(_write(tmp_path, {"index_seconds": bad}))


def test_merge_adds_stats_and_ignores_none():
    metrics = {"mrr": 0.5}
    merge_index_stats(metrics, None)
    assert metrics == {"mrr": 0.5}
    merge_index_stats(metrics, {"index_seconds": 12.0})
    assert metrics == {"mrr": 0.5, "index_seconds": 12.0}


def test_runs_that_built_one_index_add_up(tmp_path):
    path = tmp_path / "new" / "stats.json"
    for tokens_out, cost, seconds in ((100_000, 4.5, 60.0), (0, 3.0, 30.5)):
        llm = MeteredLLM(ScriptedLLM())
        llm.tokens_in, llm.tokens_out, llm.cost_usd = 1_000_000, tokens_out, cost
        add_index_stats(path, llm, seconds)
    assert load_index_stats(path) == {
        "index_cost_usd": 7.5,
        "index_seconds": 90.5,
        "index_tokens_in": 2_000_000.0,
        "index_tokens_out": 100_000.0,
    }


def test_keys_are_the_documented_four():
    assert INDEX_KEYS == ("index_cost_usd", "index_seconds", "index_tokens_in", "index_tokens_out")


def test_report_shows_index_columns_only_when_present():
    plain = EvalRun(name="a", config={}, metrics={"mrr": 0.5, "cost_usd_per_query": 0.01})
    assert "index_" not in comparison_table([plain])
    graph = EvalRun(
        name="b",
        config={},
        metrics={"mrr": 0.6, "cost_usd_per_query": 0.02, "index_cost_usd": 1.5, "index_seconds": 90.0},
    )
    table = comparison_table([plain, graph])
    header, _, row_a, row_b = table.strip().splitlines()
    assert "index_cost_usd" in header and "index_seconds" in header
    assert row_a.rstrip().endswith("– | – |")  # no index stats for the plain run
    assert row_b.rstrip().endswith("$1.5000 | 90 |")
