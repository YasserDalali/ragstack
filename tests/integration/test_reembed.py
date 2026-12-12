"""Switching models: re-embed into a new table, flip the active model, keep the old one for a rollback."""

import uuid

import psycopg
import pytest

from ragstack.domain.exceptions import EmbeddingModelMismatch, EmbeddingModelNotReady
from ragstack.domain.models import Principal
from ragstack.infrastructure.db.engine import active_model_id, make_pool, migrate
from ragstack.infrastructure.db.models import activate, drop_model, reembed, register_model
from ragstack.infrastructure.repositories.search import PostgresHybridSearch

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
