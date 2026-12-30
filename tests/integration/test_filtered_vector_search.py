"""An HNSW scan stops after `hnsw.ef_search` rows (40 by default) and the ACL filters what is left. The search
must still fill dense_k, for a tenant that owns the whole table and for one that owns a sliver of it."""

import random

import pytest

pytestmark = pytest.mark.integration


async def fill(container, tenant: str, user: str, n: int, rng: random.Random) -> None:
    ids = [f"{tenant}-{i}" for i in range(n)]
    async with container.pool.connection() as conn, conn.cursor() as cur:
        await cur.executemany(
            "INSERT INTO documents (id, tenant_id, source_name) VALUES (%s, %s, %s)",
            [(i, tenant, f"{i}.md") for i in ids],
        )
        await cur.executemany(
            "INSERT INTO access_grants (document_id, principal_type, principal_id) VALUES (%s, 'user', %s)",
            [(i, user) for i in ids],
        )
        await cur.executemany(
            "INSERT INTO chunks (id, document_id, idx, text) VALUES (%s, %s, 0, 'filler')",
            [(i, i) for i in ids],
        )
        await cur.executemany(
            f"INSERT INTO {container.embedding_table} (chunk_id, embedding) VALUES (%s, %s)",
            [(i, [rng.gauss(0, 1) for _ in range(container.embedder.dimension)]) for i in ids],
        )


async def dense_hits(container, tenant: str, user: str, k: int, rng: random.Random) -> int:
    """The production statement, on a plan that must use the HNSW index, as a large table does."""
    params = {
        "tenant": tenant,
        "user": user,
        "groups": [],
        "qvec": [rng.gauss(0, 1) for _ in range(container.embedder.dimension)],
        "qtext": "",
        "dense_k": k,
        "sparse_k": 0,
    }
    async with container.pool.connection() as conn, conn.transaction(force_rollback=True):
        for method in ("seqscan", "sort", "bitmapscan"):
            await conn.execute(f"SET LOCAL enable_{method} = off")
        plan = await (await conn.execute("EXPLAIN " + container.index.sql, params)).fetchall()
        assert any("hnsw" in row[0] for row in plan), "the test needs the HNSW plan"
        return len(await (await conn.execute(container.index.sql, params)).fetchall())


async def test_dense_search_fills_dense_k_through_the_index(container, tenant):
    rng = random.Random(7)
    await fill(container, tenant, "ann", 400, rng)
    await fill(container, f"{tenant}-small", "bo", 30, rng)
    try:
        assert await dense_hits(container, tenant, "ann", 100, rng) == 100
        assert await dense_hits(container, f"{tenant}-small", "bo", 100, rng) == 30
    finally:  # leave no vectors behind: on a reused database they would crowd the next run's index
        async with container.pool.connection() as conn:
            both = [tenant, f"{tenant}-small"]
            await conn.execute("DELETE FROM documents WHERE tenant_id = ANY(%s)", (both,))
