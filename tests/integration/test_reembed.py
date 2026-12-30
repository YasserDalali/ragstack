"""Switching models: re-embed into a new table, flip the active model, keep the old one for a rollback."""

import asyncio
import logging
import uuid

import psycopg
import pytest

from ragstack.domain.exceptions import EmbeddingModelMismatch, EmbeddingModelNotReady, RagstackError
from ragstack.domain.models import Chunk, Document, Principal
from ragstack.infrastructure.db.engine import active_model_id, make_pool, migrate
from ragstack.infrastructure.db.models import activate, drop_model, reembed, register_model
from ragstack.infrastructure.di.container import Container
from ragstack.infrastructure.repositories.search import PostgresHybridSearch
from tests.conftest import offline_settings

pytestmark = pytest.mark.integration


class Embedder:
    """name and dimension are the model's identity; the vector is [len(text), 1] so search is predictable."""

    def __init__(self, name: str, dimension: int) -> None:
        self.name, self.dimension = name, dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t))] + [1.0] * (self.dimension - 1) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


OLD, NEW = Embedder("old", 3), Embedder("new", 2)
TEXTS = {"c1": "a" * 4, "c2": "b" * 40, "c3": "c" * 400}


async def scalar(pool, sql: str):
    async with pool.connection() as conn:
        row = await (await conn.execute(sql)).fetchone()  # type: ignore[arg-type]
    return row[0]


async def add_chunk(pool, chunk_id: str, text: str, table: str = "chunk_emb_1") -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO chunks (id, document_id, idx, text) VALUES (%s, 'd1', %s, %s)",
            (chunk_id, int(chunk_id[1:]), text),
        )
        await conn.execute(
            f"INSERT INTO {table} (chunk_id, embedding) VALUES (%s, %s)",
            (chunk_id, [float(len(text)), 1.0, 1.0]),
        )


@pytest.fixture
async def pool(database_url):
    """Its own database: a document readable by everyone with three chunks embedded by the OLD model."""
    name = f"reembed_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    p = make_pool(database_url.rsplit("/", 1)[0] + f"/{name}")
    await p.open()
    await migrate(p, OLD.dimension, OLD.name)
    async with p.connection() as conn:
        await conn.execute("INSERT INTO documents (id, tenant_id, source_name) VALUES ('d1', 't', 'a.md')")
        await conn.execute(
            "INSERT INTO access_grants (document_id, principal_type) VALUES ('d1', 'everyone')"
        )
    for cid, text in TEXTS.items():
        await add_chunk(p, cid, text)
    yield p
    await p.close()
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


async def test_reembed_fills_the_new_models_table_and_a_rerun_does_nothing(pool):
    model_id = await register_model(pool, NEW.name, NEW.dimension)

    assert await reembed(pool, NEW, model_id, batch_size=2) == 3
    assert await scalar(pool, f"SELECT count(*) FROM chunk_emb_{model_id}") == 3
    assert await scalar(pool, f"SELECT vector_dims(embedding) FROM chunk_emb_{model_id} LIMIT 1") == 2
    assert await reembed(pool, NEW, model_id) == 0


async def test_activate_refuses_until_every_chunk_has_a_vector_then_switches(pool):
    model_id = await register_model(pool, NEW.name, NEW.dimension)
    await reembed(pool, NEW, model_id)
    await add_chunk(pool, "c4", "d" * 8)  # ingested by the old model while the conversion ran

    with pytest.raises(EmbeddingModelNotReady):
        await activate(pool, model_id)
    assert await active_model_id(pool, OLD) == 1  # still serving on the old model

    await reembed(pool, NEW, model_id)
    await activate(pool, model_id)

    assert await active_model_id(pool, NEW) == model_id
    with pytest.raises(EmbeddingModelMismatch):
        await active_model_id(pool, OLD)


async def test_search_ranks_on_the_new_models_vectors(pool):
    model_id = await register_model(pool, NEW.name, NEW.dimension)
    await reembed(pool, NEW, model_id)
    await activate(pool, model_id)

    index = PostgresHybridSearch(pool, NEW.dimension, f"chunk_emb_{model_id}")
    hits = await index.search(Principal(tenant_id="t", user_id="u"), "q", [40.0, 1.0], 3, 0)

    assert min(hits, key=lambda h: h.dense_rank).chunk.id == "c2"  # same vector as the query
    assert sorted(h.chunk.id for h in hits) == ["c1", "c2", "c3"]


async def test_the_old_model_is_kept_for_rollback_until_dropped(pool):
    model_id = await register_model(pool, NEW.name, NEW.dimension)
    await reembed(pool, NEW, model_id)

    with pytest.raises(ValueError):
        await drop_model(pool, 1)  # the active model cannot be dropped
    await activate(pool, model_id)
    assert await scalar(pool, "SELECT count(*) FROM chunk_emb_1") == 3  # still there for a rollback

    await drop_model(pool, 1)
    assert await scalar(pool, "SELECT to_regclass('chunk_emb_1')") is None
    assert await scalar(pool, "SELECT count(*) FROM embedding_models WHERE id = 1") == 0


# ---- a switch must never leave a chunk without a vector from the active model ----------------------


async def started_on(pool, embedder: Embedder) -> Container:
    """A process configured with `embedder`, started the way the API and the CLI start."""
    c = Container(offline_settings(pool.conninfo), pool=pool)
    c.__dict__["embedder"] = embedder  # the cached engine, as Container.with_config shares it
    await c.start()
    return c


async def ingest_late(c: Container) -> None:
    """The write an ingest ends with: one document, its chunk and the chunk's vector, in one transaction."""
    doc = Document(id="d2", tenant_id="t", source_name="late.md")
    chunk = Chunk(id="c9", index=0, text="late", document_id=doc.id)
    await c.documents.add_with_chunks(doc, [], [chunk], [[4.0, 1.0, 1.0]])


async def lock_on_chunks(pool, mode: str, granted: bool) -> None:
    """Returns once a lock of this mode on chunks is held (granted) or queued behind another (not granted)."""
    for _ in range(200):
        seen = await scalar(
            pool,
            f"SELECT count(*) FROM pg_locks WHERE relation = 'chunks'::regclass AND mode = '{mode}' "
            f"AND granted = {granted} "
            f"AND database = (SELECT oid FROM pg_database WHERE datname = current_database())",
        )
        if seen:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"no {mode} on chunks with granted={granted} after 10 s")


async def test_a_process_still_on_the_old_model_cannot_ingest_after_the_switch(pool):
    stale = await started_on(pool, OLD)  # an API that was not restarted
    model_id = await register_model(pool, NEW.name, NEW.dimension)
    await reembed(pool, NEW, model_id)
    await activate(pool, model_id)

    with pytest.raises(RagstackError, match="[Rr]estart"):
        await ingest_late(stale)

    assert await scalar(pool, "SELECT count(*) FROM documents") == 1  # nothing was saved
    assert await scalar(pool, "SELECT count(*) FROM chunks") == 3
    assert await scalar(pool, "SELECT count(*) FROM chunk_emb_1") == 3


async def test_an_ingest_that_races_the_switch_is_refused_too(pool):
    stale = await started_on(pool, OLD)
    model_id = await register_model(pool, NEW.name, NEW.dimension)
    await reembed(pool, NEW, model_id)

    async with pool.connection() as holder:  # holds the registry row: activate stops right after its lock
        await holder.execute("SELECT 1 FROM embedding_models WHERE status = 'active' FOR UPDATE")
        switching = asyncio.create_task(activate(pool, model_id))
        await lock_on_chunks(pool, "ShareLock", granted=True)
        ingesting = asyncio.create_task(ingest_late(stale))  # started on the old model, mid-switch
        await lock_on_chunks(pool, "RowExclusiveLock", granted=False)
    await asyncio.wait_for(switching, 10)

    with pytest.raises(RagstackError, match="[Rr]estart"):
        await asyncio.wait_for(ingesting, 10)

    assert await active_model_id(pool, NEW) == model_id
    assert await scalar(pool, "SELECT count(*) FROM chunks") == 3  # the late chunk was not saved,
    assert await scalar(pool, f"SELECT count(*) FROM chunk_emb_{model_id}") == 3  # so none lacks a vector


async def test_reembed_fills_a_gap_in_the_active_model_and_leaves_it_active(pool):
    async with pool.connection() as conn:  # a chunk with no vector from the active model
        await conn.execute("DELETE FROM chunk_emb_1 WHERE chunk_id = 'c2'")

    model_id = await register_model(pool, OLD.name, OLD.dimension)

    assert model_id == 1
    assert await reembed(pool, OLD, model_id) == 1
    assert await scalar(pool, "SELECT embedding::text FROM chunk_emb_1 WHERE chunk_id = 'c2'") == "[40,1,1]"
    assert await active_model_id(pool, OLD) == 1  # still active: nothing to activate
    assert await reembed(pool, OLD, model_id) == 0


async def test_startup_warns_while_chunks_have_no_vector_from_the_active_model(pool, caplog):
    async with pool.connection() as conn:
        await conn.execute("DELETE FROM chunk_emb_1 WHERE chunk_id = 'c2'")

    with caplog.at_level(logging.WARNING):
        await started_on(pool, OLD)
    assert "1 of 3 chunks" in caplog.text and "ragstack models reembed" in caplog.text

    await reembed(pool, OLD, await register_model(pool, OLD.name, OLD.dimension))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await started_on(pool, OLD)
    assert "ragstack models reembed" not in caplog.text


async def test_rollback_reembeds_what_the_old_model_missed_and_activates_it_again(pool):
    model_id = await register_model(pool, NEW.name, NEW.dimension)
    await reembed(pool, NEW, model_id)
    await activate(pool, model_id)
    async with pool.connection() as conn:  # ingested on the new model after the switch
        await conn.execute("INSERT INTO chunks (id, document_id, idx, text) VALUES ('c4', 'd1', 4, 'dddd')")
        await conn.execute(f"INSERT INTO chunk_emb_{model_id} (chunk_id, embedding) VALUES ('c4', '[4,1]')")

    assert await register_model(pool, OLD.name, OLD.dimension) == 1  # retired, back to building
    assert await reembed(pool, OLD, 1) == 1
    await activate(pool, 1)

    assert await active_model_id(pool, OLD) == 1
    assert await scalar(pool, "SELECT embedding::text FROM chunk_emb_1 WHERE chunk_id = 'c4'") == "[4,1,1]"
