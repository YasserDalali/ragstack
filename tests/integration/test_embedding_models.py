"""The database records which embedding model produced its vectors, and refuses a different one."""

import uuid

import psycopg
import pytest
from psycopg.rows import dict_row

from ragstack.application.config import RetrievalConfig
from ragstack.domain.exceptions import EmbeddingModelMismatch
from ragstack.infrastructure.db.engine import MIGRATIONS, make_pool, migrate
from ragstack.infrastructure.di.container import Container
from tests.conftest import offline_settings

pytestmark = pytest.mark.integration


async def scalar(pool, sql: str):
    async with pool.connection() as conn:
        row = await (await conn.execute(sql)).fetchone()  # type: ignore[arg-type]
    return row[0]


async def test_fresh_database_registers_the_configured_model(container: Container):
    async with container.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute("SELECT name, dimension, status FROM embedding_models")
        rows = await cur.fetchall()
    assert rows == [
        {"name": container.embedder.name, "dimension": container.embedder.dimension, "status": "active"}
    ]


async def test_starting_with_another_model_is_refused_with_a_clear_message(database_url, container):
    other = Container(offline_settings(database_url, embedding_dimension=64))  # type: ignore[arg-type]
    with pytest.raises(EmbeddingModelMismatch) as err:
        await other.start()
    await other.stop()
    assert "384" in str(err.value) and "64" in str(err.value)


@pytest.fixture
async def legacy_pool(database_url):
    """A database as the old code left it: chunks.embedding is vector(3), no registry, 0001+0002 applied."""
    name = f"legacy_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    url = database_url.rsplit("/", 1)[0] + f"/{name}"
    pool = make_pool(url)
    await pool.open()
    async with pool.connection() as conn:
        await conn.execute(
            "CREATE TABLE schema_migrations (name text PRIMARY KEY, applied_at timestamptz DEFAULT now())"
        )
        for f in ("0001_schema.sql", "0002_bm25.sql"):
            await conn.execute((MIGRATIONS / f).read_text().replace("{DIM}", "3"))  # type: ignore[arg-type]
            await conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (f,))
        await conn.execute("INSERT INTO documents (id, tenant_id, source_name) VALUES ('d1', 't', 'a.md')")
        await conn.execute(
            "INSERT INTO chunks (id, document_id, idx, text, embedding) "
            "VALUES ('c1', 'd1', 0, 'hello', '[1,0,0]')"
        )
    yield pool
    await pool.close()
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


async def test_upgrade_adopts_the_configured_model_and_moves_its_vectors(legacy_pool):
    applied = await migrate(legacy_pool, 3, "test:model")
    assert applied == [
        "0003_embedding_models.sql",
        "0004_chunk_embeddings.sql",
        "0005_graph.sql",
        "0006_graph_embedder.sql",
    ]
    name = await scalar(legacy_pool, "SELECT name FROM embedding_models WHERE status='active'")
    vec = await scalar(legacy_pool, "SELECT embedding::text FROM chunk_emb_1 WHERE chunk_id='c1'")
    cols = await scalar(
        legacy_pool,
        "SELECT array_agg(column_name::text) FROM information_schema.columns WHERE table_name='chunks'",
    )
    assert name == "test:model" and vec == "[1,0,0]" and "embedding" not in cols


async def test_upgrade_with_a_different_dimension_fails_and_changes_nothing(legacy_pool):
    with pytest.raises(psycopg.Error):
        await migrate(legacy_pool, 4, "test:model")
    has_registry = await scalar(legacy_pool, "SELECT to_regclass('embedding_models')")
    kept = await scalar(
        legacy_pool, "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL"
    )  # still in place
    assert has_registry is None and kept == 1


async def test_the_eval_sibling_container_searches_the_same_active_model(container, tenant, tmp_path):
    doc = tmp_path / "leave.md"
    doc.write_text("# Leave\n\nUnused vacation days expire on March 31.\n")
    await container.ingest_document(doc, tenant, everyone=True)

    sibling = container.with_config(RetrievalConfig())  # what `ragstack eval` does for each config
    hits, _ = await sibling.search(tenant, "erin", "when do unused vacation days expire")

    assert [h.source_name for h in hits] == ["leave.md"]
