"""HippoRAG 2 retrieval over a toy graph, with an in-memory GraphStore that shows only what a user may see.
The real SQL guarantee is in tests/integration/test_graph_acl.py; here we prove the retriever uses only
what the store returns, and that the graph finds the second hop that dense search misses."""

import json
from dataclasses import replace

import pytest

from ragstack.application.config import GraphConfig, SearchConfig
from ragstack.application.retrieval import GraphSearchIndex, QueryPlan, RetrievalPipeline
from ragstack.application.retrieval.pagerank import rank_nodes
from ragstack.domain.models import Chunk, Principal, Trace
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
    """Dense search that only finds the first hop (the question shares words with c1). With sparse_k, BM25
    finds the first hop and c3."""

    def __init__(self, visible: set[str]) -> None:
        self.visible = visible
        self.calls = []

    async def search(self, principal, query_text, query_vector, dense_k, sparse_k):
        self.calls.append((dense_k, sparse_k))
        hits = {"c1": SearchHit(chunk("c1"), SOURCES["c1"], 1, None, 0.7, None)}
        if sparse_k:
            hits["c1"] = replace(hits["c1"], sparse_rank=2, sparse_score=3.0)
            hits["c3"] = SearchHit(chunk("c3"), SOURCES["c3"], None, 1, None, 4.0)
        return [h for c, h in hits.items() if c in self.visible]


class FilterLLM:
    name = "fake"

    def __init__(self, keep: list[Triple] | None = None, reply: str | None = None) -> None:
        self.keep, self.reply = keep, reply
        self.prompts: list[str] = []

    async def complete(self, messages: list[ChatMessage], max_tokens=1024, temperature=0.0):
        self.prompts.append(messages[-1].content)
        if self.reply is not None:
            return Completion(self.reply, input_tokens=100, output_tokens=10)
        rows = [[t.subject, t.predicate, t.object] for t in self.keep or []]
        return Completion(json.dumps({"fact": rows}), input_tokens=100, output_tokens=10)


class Embedder:
    name, dimension = "fake", 1

    async def embed_query(self, text):
        return [1.0]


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
    assert set(ids) == {"c1", "c2"}  # c3 hangs on nothing the question seeds
    assert [h.dense_rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.sparse_rank is None for h in hits)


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


@pytest.mark.parametrize("reply", ["I think both", '{"fact": null}', '{"fact": 3}', '["fact"]'])
async def test_unusable_filter_reply_falls_back_to_dense(reply):
    idx, _ = index({"c1", "c2"}, FilterLLM(reply=reply))
    assert [h.chunk.id for h in await idx.search(principal(), "q", [1.0], 10, 0)] == ["c1"]


async def test_filter_cannot_invent_facts():
    invented = [Triple("Alice", "lives in", "Rome")]
    idx, _ = index({"c1", "c2"}, FilterLLM(invented))
    assert [h.chunk.id for h in await idx.search(principal(), "q", [1.0], 10, 0)] == ["c1"]


async def test_no_query_vector_uses_the_wrapped_index_unchanged():
    idx, base = index({"c1"}, FilterLLM(KEEP_BOTH))
    await idx.search(principal(), "q", None, 10, 7)
    assert base.calls == [(10, 7)]


async def test_keyword_hits_keep_their_rank_next_to_the_graph_rank():
    idx, _ = index({"c1", "c2", "c3"}, FilterLLM(KEEP_BOTH))
    hits = {h.chunk.id: h for h in await idx.search(principal(), "q", [1.0], 10, 10)}
    assert hits.keys() == {"c1", "c2", "c3"}
    assert hits["c1"].dense_rank and hits["c1"].sparse_rank == 2
    assert hits["c2"].dense_rank and hits["c2"].sparse_rank is None
    assert hits["c3"].dense_rank is None and hits["c3"].sparse_rank == 1  # BM25 alone found it


async def test_the_filters_tokens_are_counted_for_every_search_of_the_question():
    idx, _ = index({"c1", "c2"}, FilterLLM(KEEP_BOTH))
    pipe = RetrievalPipeline(idx, Embedder(), SearchConfig(rerank=False))
    trace = Trace(question="q")
    await pipe.retrieve(principal(), QueryPlan("q", ["q", "paraphrase"], "h"), trace)
    assert (trace.input_tokens, trace.output_tokens) == (300, 30)


class ManyHops(FakeStore):
    """hub sits in three chunks, so its weight is split; c9 is a dense hit that no fact links to."""

    async def top_facts(self, principal, query_vector, k):
        return [
            FactHit("c1", Triple("hub", "r", "leaf"), "hub", "leaf", 0.9),
            FactHit("c2", Triple("hub", "r", "other"), "hub", "other", 0.6),
        ]

    async def subgraph(self, principal):
        return SubGraph(
            fact_edges=[("hub", "leaf", 1.0), ("hub", "other", 1.0)],
            mentions=[("c1", "hub"), ("c1", "leaf"), ("c2", "hub"), ("c2", "other"), ("c3", "hub")],
        )

    async def chunks(self, principal, chunk_ids):
        return [(Chunk(id=c, document_id="d", index=0, text=c), "x.md") for c in chunk_ids]


class TwoDense:
    async def search(self, principal, query_text, query_vector, dense_k, sparse_k):
        c3, c9 = (Chunk(id=c, document_id="d", index=0, text=c) for c in ("c3", "c9"))
        return [SearchHit(c3, "x.md", 1, None, 0.8, None), SearchHit(c9, "x.md", 2, None, 0.3, None)]


async def ranks(**config) -> dict[str, float]:
    keep = [Triple("hub", "r", "leaf"), Triple("hub", "r", "other")]
    idx = GraphSearchIndex(TwoDense(), ManyHops(set()), FilterLLM(keep), GraphConfig(enabled=True, **config))
    hits = await idx.search(principal(), "q", [1.0], 10, 0)
    assert [h.dense_rank for h in hits] == [1, 2, 3, 4]
    return {h.chunk.id: h.dense_score or 0.0 for h in hits}


async def test_the_ranking_uses_every_part_of_the_method():
    """Seeds: hub 0.75 / 3 chunks, leaf 0.9, other 0.6, and 0.05 for c3, the best dense hit."""
    sub = await ManyHops(set()).subgraph(principal())
    seeds = {"hub": 0.25, "leaf": 0.9, "other": 0.6, "c3": 0.05}
    for damping in (0.5, 0.8):
        expected = rank_nodes(sub, seeds, damping)
        got = await ranks(damping=damping)
        assert list(got) == ["c1", "c2", "c3", "c9"]  # c9 has no link and still comes back, last
        assert got == pytest.approx({**{c: expected[c] for c in ("c1", "c2", "c3")}, "c9": 0.0})


async def test_filter_max_caps_the_kept_facts():
    assert (await ranks(filter_max=1))["c2"] < (await ranks())["c2"]


async def test_the_observer_sees_every_step_in_order():
    steps: list[str] = []
    base, store = FakeBase({"c1", "c2"}), FakeStore({"c1", "c2"})
    for llm, expected in (
        (FilterLLM(KEEP_BOTH), ["query", "dense", "facts", "filter", "subgraph", "seeds", "ppr", "result"]),
        (FilterLLM([]), ["query", "dense", "facts", "filter", "fallback", "result"]),
    ):
        steps.clear()
        idx = GraphSearchIndex(base, store, llm, GraphConfig(enabled=True), lambda s, _: steps.append(s))
        await idx.search(principal(), "q", [1.0], 10, 0)
        assert steps == expected
