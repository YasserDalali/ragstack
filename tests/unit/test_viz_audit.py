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
        ("result", {"chunks": [{"chunk": "c-public"}]}),
    ]
    checks = audit(events, HIDDEN_CHUNKS, HIDDEN_PHRASES)
    assert sum(c["count"] for c in checks) == 0
    assert len(checks) == 7  # one per step that could carry hidden data, answer included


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
