"""HippoRAG 2 retrieval over a toy graph, with an in-memory GraphStore that shows only what a user may see.
The real SQL guarantee is in tests/integration/test_graph_acl.py; here we prove the retriever uses only
what the store returns, and that the graph finds the second hop that dense search misses."""

import json

from ragstack.application.config import GraphConfig
from ragstack.application.retrieval import GraphSearchIndex
from ragstack.domain.models import Chunk, Principal
from ragstack.domain.ports import ChatMessage, Completion, FactHit, SearchHit, SubGraph, Triple
from ragstack.domain.services.graph import phrase_id

T = "t"
P = lambda text: phrase_id(T, text)  # noqa: E731

CHUNKS = {
    "c1": "Alice works at Acme.",
    "c2": "Acme is based in Paris.",
    "c3": "Bob works at Globex.",
}
FACTS = [  # chunk, triple, score the fake "embedding search" gives for the question below
    ("c1", Triple("Alice", "works at", "Acme"), 0.9),
    ("c2", Triple("Acme", "is based in", "Paris"), 0.8),
    ("c3", Triple("Bob", "works at", "Globex"), 0.1),
]
SOURCES = {"c1": "a.md", "c2": "b.md", "c3": "c.md"}


def chunk(cid: str) -> Chunk:
    return Chunk(id=cid, document_id=f"d-{cid}", index=0, text=CHUNKS[cid])


class FakeStore:
    def __init__(self, visible: set[str]) -> None:
        self.visible = visible

    def _facts(self):
        return [(c, t, s) for c, t, s in FACTS if c in self.visible]

    async def add(self, tenant_id, batch) -> None: ...

    async def top_facts(self, principal, query_vector, k):
        rows = sorted(self._facts(), key=lambda r: r[2], reverse=True)[:k]
        return [FactHit(c, t, P(t.subject), P(t.object), s) for c, t, s in rows]

    async def subgraph(self, principal):
        facts = self._facts()
        return SubGraph(
            fact_edges=[(P(t.subject), P(t.object), 1.0) for _, t, _ in facts],
            mentions=[(c, P(x)) for c, t, _ in facts for x in (t.subject, t.object)],
        )

    async def chunks(self, principal, chunk_ids):
        return [(chunk(c), SOURCES[c]) for c in chunk_ids if c in self.visible]


class FakeBase:
    """Dense search that only finds the first hop (the question shares words with c1)."""

    def __init__(self, visible: set[str]) -> None:
        self.visible = visible
        self.calls = []

    async def search(self, principal, query_text, query_vector, dense_k, sparse_k):
        self.calls.append((dense_k, sparse_k))
        return [SearchHit(chunk(c), SOURCES[c], 1, None, 0.7, None) for c in ("c1",) if c in self.visible]


class FilterLLM:
    name = "fake"

    def __init__(self, keep: list[Triple] | None = None, reply: str | None = None) -> None:
        self.keep, self.reply = keep, reply
        self.prompts: list[str] = []

    async def complete(self, messages: list[ChatMessage], max_tokens=1024, temperature=0.0):
        self.prompts.append(messages[-1].content)
        if self.reply is not None:
            return Completion(self.reply)
        rows = [[t.subject, t.predicate, t.object] for t in self.keep or []]
        return Completion(json.dumps({"fact": rows}))


def principal() -> Principal:
    return Principal(tenant_id=T, user_id="u", group_ids=[])


def index(visible: set[str], llm: FilterLLM) -> tuple[GraphSearchIndex, FakeBase]:
    base = FakeBase(visible)
    return GraphSearchIndex(base, FakeStore(visible), llm, GraphConfig(enabled=True)), base


KEEP_BOTH = [FACTS[0][1], FACTS[1][1]]


async def test_graph_finds_the_second_hop_that_dense_misses():
    idx, _ = index({"c1", "c2", "c3"}, FilterLLM(KEEP_BOTH))
    hits = await idx.search(principal(), "Where is Alice's employer based?", [1.0], 10, 0)
    ids = [h.chunk.id for h in hits]
    assert ids[:2] == ["c1", "c2"] or set(ids[:2]) == {"c1", "c2"}
    assert [h.dense_rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.sparse_rank is None for h in hits)
    assert ids.index("c2") < ids.index("c3") if "c3" in ids else True


async def test_a_chunk_the_user_cannot_see_is_never_returned_or_walked():
    idx, _ = index({"c1", "c3"}, FilterLLM(KEEP_BOTH))  # c2 (the second hop) is locked
    hits = await idx.search(principal(), "Where is Alice's employer based?", [1.0], 10, 0)
    assert "c2" not in {h.chunk.id for h in hits}


async def test_filter_only_sees_visible_facts():
    llm = FilterLLM(KEEP_BOTH)
    idx, _ = index({"c1", "c3"}, llm)
    await idx.search(principal(), "Where is Alice's employer based?", [1.0], 10, 0)
    assert "Paris" not in llm.prompts[0] and "Acme" in llm.prompts[0]


async def test_no_surviving_fact_falls_back_to_the_dense_result():
    idx, _ = index({"c1", "c2", "c3"}, FilterLLM([]))
    hits = await idx.search(principal(), "anything", [1.0], 10, 0)
    assert [h.chunk.id for h in hits] == ["c1"]
    assert hits[0].dense_score == 0.7


async def test_unparseable_filter_reply_falls_back_to_dense():
    idx, _ = index({"c1", "c2"}, FilterLLM(reply="I think both"))
    assert [h.chunk.id for h in await idx.search(principal(), "q", [1.0], 10, 0)] == ["c1"]


async def test_filter_cannot_invent_facts():
    invented = [Triple("Alice", "lives in", "Rome")]
    idx, _ = index({"c1", "c2"}, FilterLLM(invented))
    assert [h.chunk.id for h in await idx.search(principal(), "q", [1.0], 10, 0)] == ["c1"]


async def test_no_query_vector_uses_the_wrapped_index_unchanged():
    idx, base = index({"c1"}, FilterLLM(KEEP_BOTH))
    await idx.search(principal(), "q", None, 10, 7)
    assert base.calls == [(10, 7)]


async def test_observer_sees_every_step_in_order_and_fallback_when_nothing_survives():
    events: list[str] = []
    idx = GraphSearchIndex(
        FakeBase({"c1", "c2"}),
        FakeStore({"c1", "c2"}),
        FilterLLM(KEEP_BOTH),
        GraphConfig(enabled=True),
        observer=lambda step, payload: events.append(step),
    )
    await idx.search(principal(), "q", [1.0], 10, 0)
    assert events == ["query", "dense", "facts", "filter", "subgraph", "seeds", "ppr", "result"]

    events.clear()
    idx.filter.llm = FilterLLM([])  # type: ignore[assignment]
    await idx.search(principal(), "q", [1.0], 10, 0)
    assert events == ["query", "dense", "facts", "filter", "fallback"]
