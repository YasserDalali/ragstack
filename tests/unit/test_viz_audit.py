"""The leak audit must flag hidden data at each step, and stay silent when nothing hidden was touched."""

from ragstack.interfaces.viz.audit import audit

HIDDEN_CHUNKS = {"c-secret": "helix-founded.md"}
HIDDEN_PHRASES = {"p-helix": "The Helix Foundation"}


def by_name(checks):
    return {c["name"]: c for c in checks}


def test_clean_run_reports_no_leak():
    events = [
        ("dense", {"hits": [{"chunk": "c-public"}]}),
        ("facts", {"candidates": [{"chunk": "c-public"}]}),
        ("filter", {"kept": [{"chunk": "c-public"}]}),
        ("subgraph", {"chunks": ["c-public"], "phrases": ["p-orion"]}),
        ("seeds", {"weights": {"p-orion": 0.7}}),
        ("ppr", {"scores": {"p-orion": 0.4, "c-public": 0.6}}),
        ("result", {"chunks": [{"chunk": "c-public"}]}),
    ]
    checks = audit(events, HIDDEN_CHUNKS, HIDDEN_PHRASES)
    assert sum(c["count"] for c in checks) == 0
    assert len(checks) == 8  # one per step that could carry hidden data, answer included


def test_hidden_chunk_in_result_and_phrase_in_graph_are_named():
    events = [
        ("subgraph", {"chunks": ["c-public"], "phrases": ["p-helix"]}),
        ("result", {"chunks": [{"chunk": "c-secret"}]}),
        ("answer", {"evidence": ["c-secret"], "citations": []}),
    ]
    got = by_name(audit(events, HIDDEN_CHUNKS, HIDDEN_PHRASES))
    assert got["Returned documents"]["leaked"] == ["helix-founded.md"]
    assert got["Graph loaded for PageRank"]["leaked"] == ["The Helix Foundation"]
    assert got["Answer evidence and citations"]["count"] == 1
    assert got["Dense candidates"]["count"] == 0


def test_hybrid_audit_flags_a_hidden_document_in_any_list():
    from ragstack.interfaces.viz.audit import audit_hybrid

    events = [
        ("map", {"ids": ["c1", "secret"]}),
        ("dense", {"hits": [{"chunk": "c1"}]}),
        ("sparse", {"hits": []}),
        ("fuse", {"chunks": [{"chunk": "c1"}]}),
        ("result", {"chunks": [{"chunk": "c1"}]}),
    ]
    checks = {c["name"]: c for c in audit_hybrid(events, {"secret": "board.md"})}
    assert checks["Map points"]["leaked"] == ["board.md"]
    assert sum(c["count"] for c in checks.values()) == 1


def test_touched_collects_ids_from_every_kind_of_step():
    from ragstack.interfaces.viz.audit import touched

    fact = {"chunk": "c2", "s_id": "p1", "o_id": "p2"}
    events = [
        ("dense", {"hits": [{"chunk": "c1"}]}),
        ("facts", {"candidates": [fact]}),
        ("filter", {"kept": [fact]}),
        ("subgraph", {"chunks": ["c3"], "phrases": ["p3"]}),
        ("seeds", {"weights": {"p4": 1.0}}),
        ("ppr", {"scores": {"p5": 0.1}}),
        ("map", {"ids": ["c4"]}),
        ("result", {"chunks": [{"chunk": "c5"}]}),
        ("answer", {"evidence": ["c6"], "citations": [{"chunk_id": "c7"}]}),
    ]
    assert touched(events) == ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "p1", "p2", "p3", "p4", "p5"]
