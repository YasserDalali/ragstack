import json

import pytest

from ragstack.application.ingestion import GraphIndexer, OpenIE
from ragstack.domain.models import Chunk
from ragstack.domain.ports import ChatMessage, Completion, Triple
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
    def __init__(self, stored: list[Chunk] | None = None):
        self.stored = stored or []
        self.added = []

    async def add(self, tenant_id, batch):
        self.added.append((tenant_id, batch))

    async def pending(self, tenant_id, after, limit):
        done = {c for _, batch in self.added for c in batch.chunk_ids}
        return [c for c in self.stored if c.id > after and c.id not in done][:limit]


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


@pytest.mark.parametrize("reply", ["nope", "[]", '{"triples": "none"}', '{"named_entities": []}'])
async def test_a_reply_with_no_list_of_triples_is_not_an_empty_passage(reply):
    assert await OpenIE(ScriptLLM("nope", reply)).extract("x") is None
    assert await OpenIE(ScriptLLM("nope", '{"triples": []}')).extract("x") == []


async def test_openie_keeps_the_whole_rows_of_a_reply_that_was_cut_off():
    cut = '{"named_entities": ["A"], "triples": [["A", "b", "C [1]"], ["D", "e", "F"], ["G", "h'
    triples = await OpenIE(ScriptLLM("[]", cut)).extract("x")
    assert [t.subject for t in triples or []] == ["A", "D"]


@pytest.mark.parametrize("reply", ['["Alice", "Acme"]', '```json\n["Alice", "Acme"]\n```'])
async def test_a_bare_entity_list_reaches_the_triple_prompt(reply):
    llm = ScriptLLM(reply, '{"triples": []}')
    await OpenIE(llm).extract("x")
    assert '["Alice", "Acme"]' in llm.calls[1][-1].content


async def test_openie_drops_characters_that_postgres_cannot_store():
    reply = r'{"triples": [["Ac\u0000me", "ma\ud800kes", "tnt"]]}'
    assert await OpenIE(ScriptLLM("[]", reply)).extract("x") == [Triple("Acme", "makes", "tnt")]


async def test_openie_reads_two_objects_in_a_row_and_drops_phrases_of_symbols():
    reply = (
        'Sure!\n{"named_entities": ["Acme"]}\n{"triples": [["Acme", "costs", "$"], ["Acme", "makes", "tnt"]]}'
    )
    triples = await OpenIE(ScriptLLM("[]", reply)).extract("x")
    assert [(t.subject, t.predicate, t.object) for t in triples or []] == [("Acme", "makes", "tnt")]


async def test_indexer_merges_phrase_identity_but_keeps_each_fact_with_its_chunk():
    llm = ScriptLLM(
        json.dumps({"named_entities": []}),
        json.dumps({"triples": [["Alice", "works at", "ACME"], ["alice", "works at", "ACME"]]}),
    )
    indexer = GraphIndexer(OpenIE(llm), Embedder(), Store())
    batch = await indexer.prepare("t", chunks(2))
    # "Alice" and "alice" are one phrase. A duplicate fact collapses within a chunk; each chunk keeps its own.
    assert sorted(f.chunk_id for f in batch.facts) == ["c0", "c1"]
    assert set(batch.phrases) == {phrase_id("t", "Alice"), phrase_id("t", "ACME")}
    assert all(len(f.vector) == 2 for f in batch.facts)
    # the shared node depends on no single document's spelling: that document may be hidden from the user
    assert {text for text, _ in batch.phrases.values()} == {"alice", "acme"}


def chunks(n: int) -> list[Chunk]:
    return [Chunk(id=f"c{i}", document_id="d", index=i, text=f"passage {i}") for i in range(n)]


async def test_a_chunk_is_marked_read_with_no_fact_but_not_when_its_reply_was_unusable():
    store = Store()
    for reply in ('{"triples": []}', "nope"):
        indexer = GraphIndexer(OpenIE(ScriptLLM("[]", reply)), Embedder(), store)
        await indexer.save("t", await indexer.prepare("t", chunks(2)))
    assert [(t, b.chunk_ids, b.facts) for t, b in store.added] == [("t", ["c0", "c1"], [])]


async def test_build_does_what_is_pending_and_a_second_run_retries_only_what_failed():
    class Llm(ScriptLLM):
        broken = "passage 1"

        async def complete(self, messages, max_tokens=1024, temperature=0.0):
            reply = await super().complete(messages, max_tokens, temperature)
            return Completion("cut off [[") if self.broken in messages[-1].content else reply

    llm, store = Llm("[]", '{"triples": [["a1", "b", "c1"]]}'), Store(chunks(5))
    indexer = GraphIndexer(OpenIE(llm), Embedder(), store)
    assert await indexer.build("t", batch_size=2) == (4, 1)
    llm.broken, llm.calls = "none", []
    assert await indexer.build("t", batch_size=2) == (1, 0)
    assert len(llm.calls) == 2  # one chunk, two calls: what was done is not paid for again
    assert await indexer.build("t") == (0, 0)


async def test_build_carries_on_past_a_chunk_the_provider_refuses_and_stops_when_it_is_down():
    class Llm(ScriptLLM):
        refused = ("passage 1",)

        async def complete(self, messages, max_tokens=1024, temperature=0.0):
            reply = await super().complete(messages, max_tokens, temperature)
            if messages[-1].content.endswith(self.refused):
                raise TimeoutError("refused")
            return reply

    llm, store = Llm("[]", '{"triples": []}'), Store(chunks(4))
    indexer = GraphIndexer(OpenIE(llm), Embedder(), store)
    assert await indexer.build("t") == (3, 1)
    assert await indexer.build("t") == (0, 1)  # only the refused one is left: still a count, not a crash

    llm.refused, llm.calls, store.added = ("0", "1", "2", "3"), [], []
    assert await indexer.build("t", batch_size=2) == (0, 2)
    assert len(llm.calls) == 2  # the second batch was not tried
