"""Switching embedding models: build the new model's table, fill it, flip the active model, drop the old one.

register_model -> reembed -> activate. Each step can be re-run; the old model keeps serving until activate.
Every chunk must have a vector from the active model: activate checks it, and reembed restores it."""

from __future__ import annotations

from psycopg_pool import AsyncConnectionPool

from ragstack.domain.exceptions import EmbeddingModelNotReady
from ragstack.domain.models import ChunkDraft
from ragstack.domain.ports import Embedder

from .engine import embedding_table


async def register_model(pool: AsyncConnectionPool, name: str, dimension: int) -> int:
    """Id of the model to embed into, creating its table. A retired model comes back for a rollback.
    The active model is returned as it is, so reembed can fill in the vectors it lacks."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT id, dimension, status FROM embedding_models WHERE name = %s", (name,)
        )
        row = await cur.fetchone()
        if row is not None:
            model_id, stored_dim, status = row
            if stored_dim != dimension:
                raise ValueError(f"{name} was registered with {stored_dim} dims, not {dimension}")
            if status != "active":
                await conn.execute(
                    "UPDATE embedding_models SET status = 'building' WHERE id = %s", (model_id,)
                )
            return int(model_id)
        cur = await conn.execute(
            "INSERT INTO embedding_models (name, dimension, status) VALUES (%s, %s, 'building') RETURNING id",
            (name, dimension),
        )
        model_id = int((await cur.fetchone())[0])  # type: ignore[index]
        await conn.execute(
            f"CREATE TABLE {embedding_table(model_id)} ("
            f"chunk_id text PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE, "
            f"embedding vector({int(dimension)}) NOT NULL)"
        )
        await conn.execute("SELECT create_graph_vectors(%s, %s)", (model_id, int(dimension)))
        return model_id


async def reembed(pool: AsyncConnectionPool, embedder: Embedder, model_id: int, batch_size: int = 64) -> int:
    """Embeds every chunk with no vector in the model's table yet, from the text the first model saw.
    Commits per batch, so a failed run resumes where it stopped. Returns how many chunks it embedded."""
    table, total = embedding_table(model_id), 0
    while True:
        async with pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT c.id, c.context, c.text FROM chunks c "
                f"WHERE NOT EXISTS (SELECT 1 FROM {table} e WHERE e.chunk_id = c.id) ORDER BY c.id LIMIT %s",
                (batch_size,),
            )
            rows = await cur.fetchall()
        if not rows:
            break
        texts = [ChunkDraft(index=0, text=text, context=context).indexed_text for _, context, text in rows]
        vectors = await embedder.embed_documents(texts)
        async with pool.connection() as conn, conn.cursor() as cur2:
            await cur2.executemany(
                f"INSERT INTO {table} (chunk_id, embedding) VALUES (%s, %s)",
                [(cid, v) for (cid, _, _), v in zip(rows, vectors, strict=True)],
            )
        total += len(rows)
    async with pool.connection() as conn:  # after the bulk load: faster than maintaining it row by row
        await conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)"
        )
    return total


async def embedded_chunks(pool: AsyncConnectionPool, model_id: int) -> tuple[int, int]:
    """(chunks the model has a vector for, all chunks). A vector is deleted with its chunk, so the
    difference is what reembed still has to fill."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            f"SELECT (SELECT count(*) FROM {embedding_table(model_id)}), (SELECT count(*) FROM chunks)"
        )
        row = await cur.fetchone()
    assert row is not None, "two counts always come back as one row"
    return int(row[0]), int(row[1])


async def activate(pool: AsyncConnectionPool, model_id: int) -> None:
    """Makes the model active if every chunk, and every phrase and fact of the graph, has its vector. Writers
    are blocked while it checks and flips, so nothing can slip in between. Restart the API on the new model
    afterwards."""
    async with pool.connection() as conn:
        await conn.execute("LOCK TABLE chunks, graph_phrases, graph_facts IN SHARE MODE")
        cur = await conn.execute("SELECT status FROM embedding_models WHERE id = %s", (model_id,))
        row = await cur.fetchone()
        if row is None or row[0] != "building":
            raise ValueError(f"model {model_id} is not being built; run reembed first")
        cur = await conn.execute(
            f"SELECT count(*) FROM chunks c WHERE NOT EXISTS "
            f"(SELECT 1 FROM {embedding_table(model_id)} e WHERE e.chunk_id = c.id)"
        )
        missing = int((await cur.fetchone())[0])  # type: ignore[index]
        if missing:
            raise EmbeddingModelNotReady(f"{missing} chunks have no vector yet; run reembed again")
        cur = await conn.execute(
            f"SELECT (SELECT count(*) FROM graph_facts) - (SELECT count(*) FROM graph_fact_emb_{model_id}) + "
            f"(SELECT count(*) FROM graph_phrases) "
            f"- (SELECT count(*) FROM graph_phrase_emb_{model_id} WHERE linked)"
        )
        missing = int((await cur.fetchone())[0])  # type: ignore[index]
        if missing:
            raise EmbeddingModelNotReady(f"{missing} graph entries are not ready yet; run reembed again")
        await conn.execute("UPDATE embedding_models SET status = 'retired' WHERE status = 'active'")
        await conn.execute("UPDATE embedding_models SET status = 'active' WHERE id = %s", (model_id,))


async def drop_model(pool: AsyncConnectionPool, model_id: int) -> None:
    """Deletes a model's vectors. The active model cannot be dropped."""
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT status FROM embedding_models WHERE id = %s", (model_id,))
        row = await cur.fetchone()
        if row is None:
            raise ValueError(f"no model with id {model_id}")
        if row[0] == "active":
            raise ValueError("the active model cannot be dropped")
        await conn.execute(
            f"DROP TABLE IF EXISTS {embedding_table(model_id)}, graph_phrase_emb_{int(model_id)}, "
            f"graph_fact_emb_{int(model_id)}, graph_synonyms_{int(model_id)}"
        )
        await conn.execute("DELETE FROM embedding_models WHERE id = %s", (model_id,))


async def model_id_by_name(pool: AsyncConnectionPool, name: str) -> int:
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT id FROM embedding_models WHERE name = %s", (name,))
        row = await cur.fetchone()
    if row is None:
        raise ValueError(f"no model named {name}; run `ragstack models reembed` with it configured first")
    return int(row[0])
