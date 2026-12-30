"""The stored graph: what `add` links, what `ragstack graph build` still has to do, and a model switch."""

import asyncio
import uuid
from dataclasses import replace

import psycopg
import pytest

from ragstack.domain.exceptions import EmbeddingModelNotReady, EmbeddingModelSwitched
from ragstack.domain.models import AccessGrant, Chunk, Document, Principal, PrincipalType
from ragstack.domain.ports import GraphBatch, IndexedFact, Triple
from ragstack.domain.services.graph import phrase_id
from ragstack.infrastructure.db import engine
from ragstack.infrastructure.db.engine import make_pool, migrate
from ragstack.infrastructure.db.models import activate, drop_model, reembed, register_model
from ragstack.infrastructure.repositories.graph import PostgresGraph
from ragstack.infrastructure.repositories.postgres import PostgresDocuments

pytestmark = pytest.mark.integration

ANN = Principal(tenant_id="t", user_id="ann")
ALIKE = {"Quartz Ltd": [1.0, 0.0, 0.0], "Quartz Limited": [1.0, 0.1, 0.0]}  # cosine 0.995


class Embedder:
    """A vector per text: near-equal for the two Quartz spellings, orthogonal for everything else."""

    def __init__(self, name: str, dimension: int) -> None:
        self.name, self.dimension = name, dimension

    def vector(self, text: str) -> list[float]:
        near = ALIKE.get(text, [0.0, 0.0, 1.0 + len(text)])
        return (near + [0.0] * self.dimension)[: self.dimension]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(t) for t in texts]


OLD = Embedder("old", 3)


@pytest.fixture
def database(database_url):
    name = f"graph_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    yield database_url.rsplit("/", 1)[0] + f"/{name}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
async def pool(database):
    p = make_pool(database)
    await p.open()
    await migrate(p, OLD.dimension, OLD.name)
    yield p
    await p.close()


async def scalar(pool, sql: str):
    async with pool.connection() as conn:
        return (await (await conn.execute(sql)).fetchone())[0]


async def store_chunk(
    pool, cid: str, user: str = "ann", model: int = 1, embedder: Embedder = OLD, tenant: str = "t"
) -> None:
    doc = Document(id=f"d-{cid}", tenant_id=tenant, source_name=f"{cid}.md")
    grant = AccessGrant(document_id=doc.id, principal_type=PrincipalType.USER, principal_id=user)
    chunk = Chunk(id=cid, index=0, text=cid, document_id=doc.id)
    await PostgresDocuments(pool, model).add_with_chunks(doc, [grant], [chunk], [embedder.vector(cid)])


def batch(cid: str, *facts: tuple[str, str, str], embedder: Embedder = OLD, tenant: str = "t") -> GraphBatch:
    def ids(f: tuple[str, str, str]) -> tuple[str, str]:
        return phrase_id(tenant, f[0]), phrase_id(tenant, f[2])

    return GraphBatch(
        facts=[IndexedFact(cid, Triple(*f), *ids(f), embedder.vector(" ".join(f))) for f in facts],
        phrases={i: (t, embedder.vector(t)) for f in facts for i, t in zip(ids(f), f[::2], strict=True)},
        chunk_ids=[cid],
    )


async def test_two_new_phrases_that_name_each_other_are_linked_once(pool):
    """Each is the other's neighbour, so the pair comes up twice in one statement."""
    await store_chunk(pool, "c1")
    graph = PostgresGraph(pool, 1)
    await graph.add("t", batch("c1", ("Quartz Ltd", "is", "Quartz Limited")))
    sub = await graph.subgraph(ANN)
    assert [(a, b) for a, b, _ in sub.synonym_edges] == [
        tuple(sorted((phrase_id("t", "Quartz Ltd"), phrase_id("t", "Quartz Limited"))))
    ]


async def test_documents_saved_side_by_side_are_linked_to_each_other(pool):
    names = {
        "c1": "Quartz Ltd",
        "c2": "Quartz Limited",
    }  # no phrase in common, so neither waits for the other
    for cid in names:
        await store_chunk(pool, cid)
    graph = PostgresGraph(pool, 1)
    async with pool.connection() as holder:  # both saves are under way before either can finish
        await holder.execute("LOCK TABLE graph_synonyms_1 IN ACCESS EXCLUSIVE MODE")
        saves = [asyncio.create_task(graph.add("t", batch(c, (n, "is", c)))) for c, n in names.items()]
        await asyncio.sleep(0.3)
    await asyncio.wait_for(asyncio.gather(*saves), 10)
    linked = {frozenset(e[:2]) for e in (await graph.subgraph(ANN)).synonym_edges}
    assert {phrase_id("t", n) for n in names.values()} in linked


async def test_a_fact_never_shows_how_a_hidden_document_spells_a_shared_phrase(pool):
    await store_chunk(pool, "secret", user="bob")
    await store_chunk(pool, "open")
    graph = PostgresGraph(pool, 1)
    await graph.add("t", batch("secret", ("PROJECT-X", "buys", "Acme")))
    await graph.add("t", batch("open", ("Project X", "has", "a logo")))
    facts = await graph.top_facts(ANN, [0.0, 0.0, 1.0], 10)
    assert [f.triple for f in facts] == [Triple("Project X", "has", "a logo")]


async def test_a_chunk_is_returned_only_to_who_may_read_it(pool):
    await store_chunk(pool, "secret", user="bob")
    await store_chunk(pool, "open")
    graph = PostgresGraph(pool, 1)
    assert [c.id for c, _ in await graph.chunks(ANN, ["secret", "open"])] == ["open"]


async def test_a_synonym_edge_needs_both_ends_visible_and_never_crosses_tenants(pool):
    other = Principal(tenant_id="u", user_id="ann")
    await store_chunk(pool, "open")
    await store_chunk(pool, "secret", user="bob")
    await store_chunk(pool, "theirs", tenant="u")
    graph = PostgresGraph(pool, 1)
    await graph.add("t", batch("open", ("Quartz Ltd", "is", "a firm")))
    await graph.add("t", batch("secret", ("Quartz Limited", "is", "bankrupt")))
    await graph.add("u", batch("theirs", ("Quartz Limited", "is", "a firm"), tenant="u"))
    assert await scalar(pool, "SELECT count(*) FROM graph_synonyms_1") >= 1  # stored, but not for Ann
    assert (await graph.subgraph(ANN)).synonym_edges == []
    assert (await graph.subgraph(other)).synonym_edges == []
    bob = Principal(tenant_id="t", user_id="bob")  # sees only the other end, so both halves are checked
    assert (await graph.subgraph(bob)).synonym_edges == []
    crossing = (
        "SELECT count(*) FROM graph_synonyms_1 y JOIN graph_phrases a ON a.id = y.a "
        "JOIN graph_phrases b ON b.id = y.b WHERE a.tenant_id <> b.tenant_id"
    )
    assert await scalar(pool, crossing) == 0


async def test_phrases_below_the_threshold_are_not_linked(pool):
    await store_chunk(pool, "c1")
    graph = PostgresGraph(pool, 1, synonym_threshold=0.999)
    await graph.add("t", batch("c1", ("Quartz Ltd", "is", "Quartz Limited")))
    assert (await graph.subgraph(ANN)).synonym_edges == []


async def test_a_fact_repeated_in_many_chunks_takes_one_place(pool):
    graph = PostgresGraph(pool, 1)
    for i in range(30):
        await store_chunk(pool, f"c{i}")
        await graph.add("t", batch(f"c{i}", ("Acme", "is", "a firm")))
    await store_chunk(pool, "paris")
    await graph.add("t", batch("paris", ("Quartz Ltd", "is based in", "Paris")))
    facts = await graph.top_facts(ANN, OLD.vector("Acme is a firm"), 2)
    assert [f.triple.object for f in facts] == ["a firm", "Paris"]


async def test_nearer_facts_the_user_may_not_read_do_not_crowd_out_theirs(pool):
    """The vector index knows no permissions: it must go on past the hidden facts to the visible ones."""
    await store_chunk(pool, "secret", user="bob")
    await store_chunk(pool, "open")
    graph = PostgresGraph(pool, 1)

    def facts(cid: str, n: int, tilt: float) -> GraphBatch:
        b = batch(cid, *((f"{cid} {i}", "is", "a firm") for i in range(n)))
        near = [replace(f, vector=[1.0, tilt, i / 1e4]) for i, f in enumerate(b.facts)]
        return replace(b, facts=near)

    await graph.add("t", facts("secret", 600, 0.0))
    await graph.add("t", facts("open", 10, 1.0))
    async with pool.connection() as conn:  # as on a table large enough for the planner to use the index
        await conn.execute("ALTER DATABASE " + conn.info.dbname + " SET enable_seqscan = off")
        await conn.execute("ALTER DATABASE " + conn.info.dbname + " SET enable_sort = off")
    fresh = make_pool(pool.conninfo)
    await fresh.open()
    try:
        assert len(await PostgresGraph(fresh, 1).top_facts(ANN, [1.0, 0.0, 0.0], 5)) == 5
    finally:
        await fresh.close()


async def test_a_chunk_is_pending_until_it_was_read_and_is_never_added_twice(pool):
    for cid in ("c1", "c2", "c3"):
        await store_chunk(pool, cid)
    graph = PostgresGraph(pool, 1)
    await graph.add("t", batch("c1", ("Acme", "makes", "tnt")))
    await graph.add("t", batch("c1", ("Acme", "makes", "tnt")))  # two builds at once
    await graph.add("t", GraphBatch(chunk_ids=["c2"]))  # read, and it states no fact
    assert await scalar(pool, "SELECT count(*) FROM graph_facts") == 1
    assert [c.id for c in await graph.pending("t", "", 10)] == ["c3"]
    assert await graph.pending("t", "c3", 10) == [] == await graph.pending("other", "", 10)
    assert (await graph.count_pending("t"), await graph.count_pending(), await graph.count_pending("x")) == (
        1,
        1,
        0,
    )
    await PostgresDocuments(pool, 1).soft_delete("t", "d-c3")
    assert await graph.count_pending("t") == 0


@pytest.mark.parametrize("dimension", [3, 2])
async def test_a_model_switch_takes_the_graph_along(pool, dimension):
    new = Embedder("new", dimension)
    await store_chunk(pool, "c1")
    old_graph = PostgresGraph(pool, 1)
    await old_graph.add("t", batch("c1", ("Quartz Ltd", "is", "Quartz Limited")))
    before = await old_graph.subgraph(ANN)

    model_id = await register_model(pool, new.name, new.dimension)
    await reembed(pool, new, model_id)  # chunks only
    with pytest.raises(EmbeddingModelNotReady, match="graph"):
        await activate(pool, model_id)
    new_graph = PostgresGraph(pool, model_id)
    assert await new_graph.reembed(new, batch_size=1) == 3  # two phrases and a fact
    assert await new_graph.reembed(new) == 0
    await activate(pool, model_id)

    after = await new_graph.subgraph(ANN)
    assert (after.fact_edges, sorted(after.mentions)) == (before.fact_edges, sorted(before.mentions))
    assert [e[:2] for e in after.synonym_edges] == [e[:2] for e in before.synonym_edges] != []
    assert len(await new_graph.top_facts(ANN, new.vector("Quartz Ltd"), 5)) == 1

    # a process still on the old model saves nothing, and its chunk stays pending
    await store_chunk(pool, "c2", model=model_id, embedder=new)
    late = ("Quartz Ltd", "sells", "sand")
    with pytest.raises(EmbeddingModelSwitched):
        await old_graph.add("t", batch("c2", late))
    assert await new_graph.count_pending() == 1
    await new_graph.add("t", batch("c2", late, embedder=new))

    # rollback: the old model gets what it missed
    assert await register_model(pool, OLD.name, OLD.dimension) == 1
    await reembed(pool, OLD, 1)
    with pytest.raises(EmbeddingModelNotReady, match="graph"):
        await activate(pool, 1)
    assert await old_graph.reembed(OLD) == 2  # the fact and "sand"
    await activate(pool, 1)
    assert len(await old_graph.top_facts(ANN, OLD.vector("sand"), 5)) == 2

    await drop_model(pool, model_id)
    left = "SELECT count(*) FROM pg_tables WHERE tablename LIKE 'graph%' AND tablename ~ '_2$'"
    assert await scalar(pool, left) == 0


async def test_a_graph_save_that_races_the_switch_is_refused(pool):
    new = Embedder("new", 2)
    await store_chunk(pool, "c1")
    model_id = await register_model(pool, new.name, new.dimension)
    await reembed(pool, new, model_id)
    async with pool.connection() as holder:  # holds the registry row: activate stops right after its locks
        await holder.execute("SELECT 1 FROM embedding_models WHERE status = 'active' FOR UPDATE")
        switching = asyncio.create_task(activate(pool, model_id))
        await asyncio.sleep(0.3)
        saving = asyncio.create_task(PostgresGraph(pool, 1).add("t", batch("c1", ("Acme", "makes", "tnt"))))
        await asyncio.sleep(0.3)
    await asyncio.wait_for(switching, 10)
    with pytest.raises(EmbeddingModelSwitched):
        await asyncio.wait_for(saving, 10)
    assert await PostgresGraph(pool, model_id).count_pending() == 1


async def test_a_database_in_the_middle_of_a_switch_gets_graph_tables_for_both_models(
    database, monkeypatch, tmp_path
):
    pool = make_pool(database)
    await pool.open()
    try:
        for sql in sorted(engine.MIGRATIONS.glob("000[1-4]*.sql")):
            (tmp_path / sql.name).write_text(sql.read_text())
        with monkeypatch.context() as before:
            before.setattr(engine, "MIGRATIONS", tmp_path)
            await migrate(pool, 3, "old")
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO embedding_models (name, dimension, status) VALUES ('new', 8, 'building')"
            )
        assert await migrate(pool, 3, "old") == ["0005_graph.sql", "0006_jobs.sql"]
        tables = "SELECT count(*) FROM pg_tables WHERE tablename LIKE 'graph%' AND tablename ~ '_[12]$'"
        assert await scalar(pool, tables) == 6
    finally:
        await pool.close()
