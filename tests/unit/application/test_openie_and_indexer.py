import json

from ragstack.application.ingestion import GraphIndexer, OpenIE
from ragstack.domain.models import Chunk
from ragstack.domain.ports import ChatMessage, Completion
from ragstack.domain.services.graph import phrase_id


class ScriptLLM:
    name = "fake"

    def __init__(self, entities, triples) -> None:
        self.entities, self.triples = entities, triples
        self.calls: list[list[ChatMessage]] = []

    async def complete(self, messages, max_tokens=1024, temperature=0.0):
        self.calls.append(messages)
        if "extract named entities" in messages[0].content:
            return Completion(self.entities)
        return Completion(self.triples)


class Embedder:
    name, dimension = "fake", 2

    async def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]

    async def embed_query(self, text):
        return [1.0, 1.0]


class Store:
    def __init__(self):
        self.added = []

    async def add(self, tenant_id, batch):
        self.added.append((tenant_id, batch))


def llm_ok():
    return ScriptLLM(
        json.dumps({"named_entities": ["Alice", "Acme"]}),
        "```json\n"
        + json.dumps({"triples": [["Alice", "works at", "Acme"], ["bad"], ["", "x", "y"]]})
        + "\n```",
    )


async def test_openie_runs_ner_then_triples_and_drops_malformed_rows():
    llm = llm_ok()
    triples = await OpenIE(llm).extract("Alice works at Acme.")
    assert [(t.subject, t.predicate, t.object) for t in triples] == [("Alice", "works at", "Acme")]
    assert len(llm.calls) == 2
    assert "Alice" in llm.calls[1][-1].content  # the entity list reaches the triple prompt
    assert llm.calls[0][-1].content == "Alice works at Acme."


async def test_openie_returns_nothing_for_non_json():
    assert await OpenIE(ScriptLLM("nope", "nope")).extract("x") == []


async def test_indexer_merges_phrase_identity_but_keeps_each_fact_with_its_chunk():
    llm = ScriptLLM(
        json.dumps({"named_entities": []}),
        json.dumps({"triples": [["Alice", "works at", "ACME"], ["alice", "works at", "ACME"]]}),
    )
    chunks = [
        Chunk(id="c1", document_id="d", index=0, text="one"),
        Chunk(id="c2", document_id="d", index=1, text="two"),
    ]
    indexer = GraphIndexer(OpenIE(llm), Embedder(), Store())
    batch = await indexer.prepare("t", chunks)
    # "Alice" and "alice" are one phrase. A duplicate fact collapses within a chunk; each chunk keeps its own.
    assert sorted(f.chunk_id for f in batch.facts) == ["c1", "c2"]
    assert set(batch.phrases) == {phrase_id("t", "Alice"), phrase_id("t", "ACME")}
    assert all(len(f.vector) == 2 for f in batch.facts)


async def test_indexer_saves_nothing_when_there_are_no_facts():
    store = Store()
    indexer = GraphIndexer(OpenIE(ScriptLLM("x", "x")), Embedder(), store)
    batch = await indexer.prepare("t", [Chunk(id="c", document_id="d", index=0, text="t")])
    await indexer.save("t", batch)
    assert store.added == []


async def test_openie_accepts_two_json_objects_in_one_reply():
    """Seen with Haiku: the entity list and the triples come back as two objects, one after the other."""
    both = '{"named_entities": ["Jonas Weber"]}\n\n{"triples": [["Jonas Weber", "leads", "Project Atlas"]]}'
    triples = await OpenIE(ScriptLLM(both, both)).extract("Jonas Weber leads Project Atlas.")
    assert [(t.subject, t.object) for t in triples] == [("Jonas Weber", "Project Atlas")]


async def test_openie_accepts_prose_around_the_json():
    reply = 'Here you go:\n```json\n{"triples": [["A", "r", "B"]]}\n```\nHope that helps.'
    assert len(await OpenIE(ScriptLLM("x", reply)).extract("A r B.")) == 1
