"""HippoRAG 2's graph obeys the ACL in SQL, against real pgvector. Alice cannot read the HR document that
holds the second hop, so it must not appear as a chunk, a fact, a phrase edge or a seed."""

import json
import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from ragstack.application.config import RetrievalConfig
from ragstack.domain.ports import Completion
from ragstack.infrastructure.di.container import Container
from tests.conftest import offline_settings

pytestmark = pytest.mark.integration

PUBLIC = "Alice works at Acme."
HR_ONLY = "Acme is based in Paris."
QUESTION = "Where is the employer of Alice based?"


class RuleLLM:
    """OpenIE and the fact filter by rule: 'X verb Y.' becomes one triple, and the filter keeps all."""

    name = "rule"

    async def complete(self, messages, max_tokens=1024, temperature=0.0):
        system, last = messages[0].content, messages[-1].content
        if "extract named entities" in system:
            return Completion(json.dumps({"named_entities": re.findall(r"[A-Z]\w+", last)}))
        if "RDF" in system:
            passage = re.search(r"```\n(.*?)\n```", last, re.S).group(1)  # type: ignore[union-attr]
            m = re.match(r"(\w+) (.+) (\w+)\.$", passage)
            rows = [[m.group(1), m.group(2), m.group(3)]] if m else []
            return Completion(json.dumps({"triples": rows}))
        return Completion(last[last.index("{") :])  # the filter keeps every candidate


@pytest.fixture
async def graph_container(database_url: str) -> AsyncIterator[Container]:
    config = RetrievalConfig(graph={"enabled": True}, search={"rerank": False, "final_k": 10})  # type: ignore[arg-type]
    c = Container(offline_settings(database_url), config)
    c.__dict__["llm"] = RuleLLM()
    await c.start()
    try:
        yield c
    finally:
        await c.stop()


@pytest.fixture
async def world(graph_container: Container, tenant: str, tmp_path: Path) -> dict[str, str]:
    c = graph_container
    await c.access.ensure_user(tenant, "alice", [])
    await c.access.ensure_user(tenant, "carol", ["hr"])
    (tmp_path / "public.txt").write_text(PUBLIC)
    (tmp_path / "hr.txt").write_text(HR_ONLY)
    pub, _ = await c.ingest_document(tmp_path / "public.txt", tenant, everyone=True)
    hr, _ = await c.ingest_document(tmp_path / "hr.txt", tenant, groups=["hr"])
    return {"public": pub.id, "hr": hr.id}


async def texts(c: Container, tenant: str, user: str) -> list[str]:
    hits, _ = await c.search(tenant, user, QUESTION)
    return [h.chunk.text for h in hits]


async def test_second_hop_is_found_for_the_user_who_may_read_it(graph_container, tenant, world):
    assert HR_ONLY in await texts(graph_container, tenant, "carol")


async def test_second_hop_never_reaches_a_user_who_may_not(graph_container, tenant, world):
    assert all("Paris" not in t for t in await texts(graph_container, tenant, "alice"))


async def test_facts_phrases_and_edges_are_cut_to_the_visible_chunks(graph_container, tenant, world):
    c = graph_container
    alice = await c.access.resolve(tenant, "alice")
    facts = await c.graph_store.top_facts(alice, await c.embedder.embed_query(QUESTION), 20)
    assert {(f.triple.subject, f.triple.object) for f in facts} == {("Alice", "Acme")}
    sub = await c.graph_store.subgraph(alice)
    visible_chunks = {cid for cid, _ in sub.mentions}
    assert len(visible_chunks) == 1
    assert len(sub.fact_edges) == 1  # Acme-Paris is not an edge for her
    assert await c.graph_store.chunks(alice, ["nonexistent"]) == []


async def test_deleting_the_document_removes_the_hop_immediately(graph_container, tenant, world):
    assert await graph_container.documents.soft_delete(tenant, world["hr"])
    assert all("Paris" not in t for t in await texts(graph_container, tenant, "carol"))


async def test_two_new_synonymous_phrases_in_one_batch_store_one_edge(graph_container, tenant, world):
    """Regression: each new phrase finds the other, and one upsert must not propose the pair twice."""
    from ragstack.domain.ports import GraphBatch, IndexedFact, Triple
    from ragstack.domain.services.graph import phrase_id

    c = graph_container
    [vec] = await c.embedder.embed_documents(["quartz"])
    a, b = phrase_id(tenant, "Quartz Ltd"), phrase_id(tenant, "QUARTZ Limited")
    async with c.graph_store.pool.connection() as conn:
        row = await (
            await conn.execute("SELECT id FROM chunks WHERE document_id = %s", (world["public"],))
        ).fetchone()
    batch = GraphBatch(
        [IndexedFact(row[0], Triple("Quartz Ltd", "is", "QUARTZ Limited"), a, b, vec)],
        {a: ("Quartz Ltd", vec), b: ("QUARTZ Limited", vec)},
    )
    await c.graph_store.add(tenant, batch)
    async with c.graph_store.pool.connection() as conn:
        n = await (
            await conn.execute(
                "SELECT count(*) FROM graph_synonyms WHERE a = %s OR b = %s", (min(a, b), min(a, b))
            )
        ).fetchone()
    assert n[0] == 1
