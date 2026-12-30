"""Leak audit. Replays what a query touched, step by step, against the set of chunks and phrases the user may
NOT see (computed by its own ACL query, a different code path from the retrieval SQL). Pure: no I/O."""

from __future__ import annotations

from typing import Any

Event = tuple[str, dict[str, Any]]


def touched(events: list[Event]) -> list[str]:
    """Every chunk and phrase id a run carried, so that each can be looked up, whatever tenant it is of."""
    ids: set[str] = set()
    for _, p in events:
        ids |= {h["chunk"] for key in ("hits", "candidates", "kept", "chunks") for h in _rows(p.get(key))}
        ids |= {
            x for key in ("candidates", "kept") for h in _rows(p.get(key)) for x in (h["s_id"], h["o_id"])
        }
        ids |= {
            i
            for key in ("chunks", "phrases", "ids", "evidence")
            for i in p.get(key, [])
            if isinstance(i, str)
        }
        ids |= {*p.get("weights", {}), *p.get("scores", {})}
        ids |= {c["chunk_id"] for c in p.get("citations", [])}
    return sorted(ids)


def _rows(value: Any) -> list[dict[str, Any]]:
    return [r for r in value or [] if isinstance(r, dict)]


def _items(ids: list[str], forbidden: dict[str, str]) -> list[str]:
    return sorted({forbidden[i] for i in ids if i in forbidden})


def audit(
    events: list[Event], forbidden_chunks: dict[str, str], forbidden_phrases: dict[str, str]
) -> list[dict[str, Any]]:
    """One check per step that could carry hidden data. `forbidden_*` map an id to a label (source or phrase).
    Each check lists the hidden items it found; an empty list means that step was clean."""
    by: dict[str, dict[str, Any]] = {}
    for step, payload in events:
        by[step] = payload
    checks: list[tuple[str, str, list[str]]] = []

    def add(name: str, why: str, items: list[str]) -> None:
        checks.append((name, why, items))

    add(
        "Dense candidates",
        "documents the embedding search returned",
        _items([h["chunk"] for h in by.get("dense", {}).get("hits", [])], forbidden_chunks),
    )
    add(
        "Candidate facts",
        "facts matched to the question",
        _items([f["chunk"] for f in by.get("facts", {}).get("candidates", [])], forbidden_chunks),
    )
    add(
        "Filter input and output",
        "facts the LLM saw and kept",
        _items([f["chunk"] for f in by.get("filter", {}).get("kept", [])], forbidden_chunks),
    )
    sub = by.get("subgraph", {})
    add(
        "Graph loaded for PageRank",
        "documents and entities in the walked graph",
        _items(sub.get("chunks", []), forbidden_chunks) + _items(sub.get("phrases", []), forbidden_phrases),
    )
    seeds = list(by.get("seeds", {}).get("weights", {}))
    add(
        "PageRank seeds",
        "nodes the walk starts from",
        _items(seeds, forbidden_chunks) + _items(seeds, forbidden_phrases),
    )
    add(
        "Returned documents",
        "the ranked result",
        _items([c["chunk"] for c in by.get("result", {}).get("chunks", [])], forbidden_chunks),
    )
    walked = list(by.get("ppr", {}).get("scores", {}))
    add(
        "PageRank mass",
        "nodes the walk gave weight to",
        _items(walked, forbidden_chunks) + _items(walked, forbidden_phrases),
    )
    ans = by.get("answer", {})
    shown = list(ans.get("evidence", [])) + [c["chunk_id"] for c in ans.get("citations", [])]
    add("Answer evidence and citations", "what the model read and cited", _items(shown, forbidden_chunks))
    return [{"name": n, "why": w, "leaked": it, "count": len(it)} for n, w, it in checks]


def audit_hybrid(events: list[Event], forbidden_chunks: dict[str, str]) -> list[dict[str, Any]]:
    """Hybrid retrieval: each list a step produced, checked against what the user may not see."""
    by: dict[str, dict[str, Any]] = {}
    for step, payload in events:
        by[step] = payload
    ans = by.get("answer", {})
    shown = list(ans.get("evidence", [])) + [c["chunk_id"] for c in ans.get("citations", [])]
    checks = [
        ("Map points", "documents drawn on the map", by.get("map", {}).get("ids", [])),
        (
            "Dense candidates",
            "documents the embedding search returned",
            [h["chunk"] for h in by.get("dense", {}).get("hits", [])],
        ),
        (
            "Sparse candidates",
            "documents the keyword search returned",
            [h["chunk"] for h in by.get("sparse", {}).get("hits", [])],
        ),
        (
            "Fused ranking",
            "documents after rank fusion",
            [h["chunk"] for h in by.get("fuse", {}).get("chunks", [])],
        ),
        (
            "Returned documents",
            "the ranked result",
            [h["chunk"] for h in by.get("result", {}).get("chunks", [])],
        ),
        ("Answer evidence and citations", "what the model read and cited", shown),
    ]
    out = []
    for name, why, ids in checks:
        items = _items(list(ids), forbidden_chunks)
        out.append({"name": name, "why": why, "leaked": items, "count": len(items)})
    return out
