"""Connection pool + migration runner. Plain SQL files, applied in order, recorded in schema_migrations."""

from __future__ import annotations

from pathlib import Path

from pgvector.psycopg import register_vector_async
from procrastinate.schema import SchemaManager
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from ragstack.domain.exceptions import EmbeddingModelMismatch
from ragstack.domain.ports import Embedder

MIGRATIONS = Path(__file__).parent / "migrations"


async def _configure(conn: AsyncConnection) -> None:
    """Runs on every new pooled connection. The extension must exist before the type can be registered,
    and the first connection arrives before any migration has run, so create it here (idempotent).
    pg_search warns on every join it cannot push down (our ACL join), so its planner warnings are off."""
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await conn.execute("SET paradedb.planner_warnings = 'Off'")
    # An HNSW scan returns ef_search rows (40 by default) and the ACL join drops some of them, so dense search
    # silently came back short of dense_k. An iterative scan (pgvector 0.8+) goes on until the LIMIT is filled
    # or hnsw.max_scan_tuples (20,000) is reached; strict order keeps the ranks that fusion reads correct.
    await conn.execute("SET hnsw.iterative_scan = 'strict_order'")
    await conn.execute("SET hnsw.ef_search = 200")
    await conn.commit()
    await register_vector_async(conn)


def make_pool(database_url: str, max_size: int = 10) -> AsyncConnectionPool:
    return AsyncConnectionPool(database_url, min_size=1, max_size=max_size, open=False, configure=_configure)


async def migrate(pool: AsyncConnectionPool, dimension: int, model: str) -> list[str]:
    applied: list[str] = []
    async with pool.connection() as conn:
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name text PRIMARY KEY, applied_at timestamptz DEFAULT now())"
        )
        done = {r[0] for r in await (await conn.execute("SELECT name FROM schema_migrations")).fetchall()}
        for sql_file in sorted(MIGRATIONS.glob("*.sql")):
            if sql_file.name in done:
                continue
            sql = sql_file.read_text().replace("{DIM}", str(dimension))
            sql = sql.replace("{MODEL}", model.replace("'", "''"))
            await conn.execute(sql)  # type: ignore[arg-type,unused-ignore]
            await conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (sql_file.name,))
            applied.append(sql_file.name)
        if "procrastinate" not in done:  # the queue's own tables, shipped with the library
            await conn.execute(SchemaManager.get_schema())
            await conn.execute("INSERT INTO schema_migrations (name) VALUES ('procrastinate')")
            applied.append("procrastinate")
        await conn.commit()
    return applied


async def active_model_id(pool: AsyncConnectionPool, embedder: Embedder) -> int:
    """Id of the model that produced the stored vectors. Raises if the embedder is not that model."""
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT id, name, dimension FROM embedding_models WHERE status = 'active'")
        row = await cur.fetchone()
    assert row is not None, "migration 0003 registers the first model"
    model_id, name, dimension = row
    if (name, dimension) != (embedder.name, embedder.dimension):
        raise EmbeddingModelMismatch(name, dimension, embedder.name, embedder.dimension)
    return int(model_id)


def embedding_table(model_id: int) -> str:
    """Name of the table holding one model's vectors. The id is an integer, so it is safe in SQL."""
    return f"chunk_emb_{model_id}"
