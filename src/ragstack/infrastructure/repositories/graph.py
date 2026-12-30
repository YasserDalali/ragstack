"""GraphStore on Postgres. Every read starts from the same `visible` CTE as hybrid search, so a fact,
phrase, edge or chunk reaches a user only through a chunk of a document that user can read."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from psycopg import AsyncCursor
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from ragstack.domain.exceptions import EmbeddingModelSwitched
from ragstack.domain.models import Chunk, Principal
from ragstack.domain.ports import Embedder
from ragstack.domain.ports.graph import FactHit, GraphBatch, SubGraph, Triple
from ragstack.domain.services.graph import normalize_phrase

from .postgres import _chunk
from .search import VISIBLE_CTE

_VISIBLE_FACTS = """
vf AS (
    SELECT f.chunk_id, f.subject_id, f.object_id
    FROM graph_facts f
    JOIN chunks c ON c.id = f.chunk_id
    JOIN visible v ON v.id = c.document_id
)"""

_TOP_FACTS = (
    "WITH "
    + VISIBLE_CTE
    + """
SELECT f.chunk_id, f.subject_id, f.object_id, f.subject, f.predicate, f.object,
       1 - (e.embedding <=> %(qvec)s::vector) AS score
FROM graph_fact_emb___M__ e
JOIN graph_facts f ON f.id = e.fact_id
JOIN chunks c ON c.id = f.chunk_id
JOIN visible v ON v.id = c.document_id
ORDER BY e.embedding <=> %(qvec)s::vector
LIMIT %(k)s
"""
)

_ALL_FACTS = (
    "WITH "
    + VISIBLE_CTE
    + """
SELECT f.chunk_id, f.subject_id, f.object_id, f.subject, f.predicate, f.object
FROM graph_facts f JOIN chunks c ON c.id = f.chunk_id JOIN visible v ON v.id = c.document_id
ORDER BY f.id
"""
)

_SUBGRAPH = (
    "WITH "
    + VISIBLE_CTE
    + ","
    + _VISIBLE_FACTS
    + """,
vp AS (SELECT subject_id AS p FROM vf UNION SELECT object_id FROM vf)
SELECT 'fact' AS kind, LEAST(subject_id, object_id) AS a, GREATEST(subject_id, object_id) AS b,
       count(*)::float8 AS w
FROM vf WHERE subject_id <> object_id GROUP BY 2, 3
UNION ALL
SELECT 'mention', chunk_id, p, 1.0
FROM (SELECT chunk_id, subject_id AS p FROM vf UNION SELECT chunk_id, object_id FROM vf) m
UNION ALL
SELECT 'synonym', y.a, y.b, y.score::float8
FROM graph_synonyms___M__ y
WHERE y.a IN (SELECT p FROM vp) AND y.b IN (SELECT p FROM vp)
"""
)

_CHUNKS = (
    "WITH "
    + VISIBLE_CTE
    + """
SELECT c.*, v.source_name FROM chunks c JOIN visible v ON v.id = c.document_id
WHERE c.id = ANY(%(ids)s)
"""
)

_PENDING = """
SELECT c.* FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE d.tenant_id = %(tenant)s AND d.deleted_at IS NULL AND c.id > %(after)s
  AND NOT EXISTS (SELECT 1 FROM graph_chunks g WHERE g.chunk_id = c.id)
ORDER BY c.id LIMIT %(limit)s
"""

# Nearest neighbours of the given phrases among the tenant's phrases, kept above the threshold. A phrase of
# two or fewer letters/digits is skipped, as in the reference code. Pairs are stored once (a < b), and two
# new phrases find each other, so the pairs are grouped: one upsert must not propose a pair twice.
_LINK = """
WITH new AS (
    SELECT e.phrase_id AS id, e.embedding, p.tenant_id
    FROM graph_phrase_emb___M__ e JOIN graph_phrases p ON p.id = e.phrase_id
    WHERE e.phrase_id = ANY(%(ids)s) AND char_length(regexp_replace(p.text, '[^A-Za-z0-9]', '', 'g')) > 2
), pairs AS (
    SELECT LEAST(new.id, n.id) AS a, GREATEST(new.id, n.id) AS b, max(n.score) AS score
    FROM new CROSS JOIN LATERAL (
        SELECT q.id, 1 - (e.embedding <=> new.embedding) AS score
        FROM graph_phrase_emb___M__ e JOIN graph_phrases q ON q.id = e.phrase_id
        WHERE q.tenant_id = new.tenant_id AND q.id <> new.id
          AND char_length(regexp_replace(q.text, '[^A-Za-z0-9]', '', 'g')) > 2
        ORDER BY e.embedding <=> new.embedding
        LIMIT %(k)s
    ) n
    WHERE n.score >= %(threshold)s
    GROUP BY 1, 2
), stored AS (
    INSERT INTO graph_synonyms___M__ (a, b, score) SELECT a, b, score FROM pairs
    ON CONFLICT (a, b) DO UPDATE SET score = GREATEST(graph_synonyms___M__.score, EXCLUDED.score)
)
UPDATE graph_phrase_emb___M__ SET linked = true WHERE phrase_id = ANY(%(ids)s)
"""


def _acl(principal: Principal) -> dict[str, Any]:
    return {"tenant": principal.tenant_id, "user": principal.user_id, "groups": list(principal.group_ids)}


class PostgresGraph:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        model_id: int,
        synonym_threshold: float = 0.8,
        synonym_k: int = 100,
    ) -> None:
        self.pool = pool
        self.model_id = model_id  # whose vectors this process reads and writes
        self.synonym_threshold = synonym_threshold
        self.synonym_k = synonym_k

    def _sql(self, statement: str) -> str:
        return statement.replace("__M__", str(int(self.model_id)))

    def _link(self, ids: list[str]) -> dict[str, Any]:
        return {"ids": ids, "k": self.synonym_k, "threshold": self.synonym_threshold}

    # ---- writing -------------------------------------------------------------------------
    async def add(self, tenant_id: str, batch: GraphBatch) -> None:
        async with self.pool.connection() as conn, conn.cursor() as cur:  # one transaction
            # one writer per tenant at a time, or two new phrases saved side by side would never be linked
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"graph:{tenant_id}",)
            )
            await cur.execute(
                "INSERT INTO graph_chunks SELECT unnest(%s::text[]) ON CONFLICT DO NOTHING RETURNING chunk_id",
                (batch.chunk_ids,),
            )
            mine = {r[0] for r in await cur.fetchall()}  # the rest were indexed by someone else meanwhile
            facts = [(uuid4().hex, f) for f in batch.facts if f.chunk_id in mine]
            used = {p for _, f in facts for p in (f.subject_id, f.object_id)}
            phrases = [(pid, *batch.phrases[pid]) for pid in sorted(used)]
            await cur.executemany(
                "INSERT INTO graph_phrases (id, tenant_id, text) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                [(pid, tenant_id, text) for pid, text, _ in phrases],
            )
            await cur.executemany(
                "INSERT INTO graph_facts (id, chunk_id, subject_id, subject, predicate, object_id, object) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                [
                    (
                        i,
                        f.chunk_id,
                        f.subject_id,
                        f.triple.subject,
                        f.triple.predicate,
                        f.object_id,
                        f.triple.object,
                    )
                    for i, f in facts
                ],
            )
            # as for chunks: `models activate` locks these tables, so a process still on the old model stops here
            await cur.execute(
                "SELECT 1 FROM embedding_models WHERE id = %s AND status = 'active'", (self.model_id,)
            )
            if await cur.fetchone() is None:
                raise EmbeddingModelSwitched()
            await self._store_vectors(cur, [(p, v) for p, _, v in phrases], [(i, f.vector) for i, f in facts])
            await cur.execute(self._sql(_LINK), self._link([p for p, _, _ in phrases]))

    async def _store_vectors(
        self,
        cur: AsyncCursor[Any],
        phrases: list[tuple[str, list[float]]],
        facts: list[tuple[str, list[float]]],
    ) -> None:
        for table, key, rows in (("phrase", "phrase_id", phrases), ("fact", "fact_id", facts)):
            await cur.executemany(
                f"INSERT INTO graph_{table}_emb_{self.model_id} ({key}, embedding) VALUES (%s,%s) "
                "ON CONFLICT DO NOTHING",
                rows,
            )

    async def reembed(self, embedder: Embedder, batch_size: int = 64) -> int:
        """Gives every phrase and fact a vector from this model, and phrases their synonym edges. No LLM call:
        the text is stored. Commits per batch, so a stopped run resumes. Returns how many it embedded."""
        total = 0
        for table, text in (
            ("phrase", "t.text"),
            ("fact", "t.subject || ' ' || t.predicate || ' ' || t.object"),
        ):
            missing = (
                f"SELECT t.id, {text} FROM graph_{table}s t WHERE NOT EXISTS (SELECT 1 FROM "
                f"graph_{table}_emb_{self.model_id} e WHERE e.{table}_id = t.id) ORDER BY t.id LIMIT %s"
            )
            while rows := await self._fetch(missing, (batch_size,)):
                vectors = await embedder.embed_documents([r[1] for r in rows])
                new = [(r[0], v) for r, v in zip(rows, vectors, strict=True)]
                async with self.pool.connection() as conn, conn.cursor() as cur:
                    await self._store_vectors(cur, *((new, []) if table == "phrase" else ([], new)))
                total += len(new)
        # after all vectors are in, so that a phrase can find every neighbour
        unlinked = f"SELECT phrase_id FROM graph_phrase_emb_{self.model_id} WHERE NOT linked LIMIT %s"
        while rows := await self._fetch(unlinked, (batch_size,)):
            async with self.pool.connection() as conn:
                await conn.execute(self._sql(_LINK), self._link([r[0] for r in rows]))
        return total

    async def _fetch(self, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        async with self.pool.connection() as conn:
            return await (await conn.execute(sql, params)).fetchall()

    # ---- what is left to index -------------------------------------------------------------
    async def pending(self, tenant_id: str, after: str, limit: int) -> list[Chunk]:
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(_PENDING, {"tenant": tenant_id, "after": after, "limit": limit})
            return [_chunk(r) for r in await cur.fetchall()]

    async def count_pending(self, tenant_id: str | None = None) -> int:
        """Live chunks with no graph, in one tenant or in all."""
        rows = await self._fetch(
            "SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.deleted_at IS NULL AND (%s::text IS NULL OR d.tenant_id = %s) "
            "AND NOT EXISTS (SELECT 1 FROM graph_chunks g WHERE g.chunk_id = c.id)",
            (tenant_id, tenant_id),
        )
        return int(rows[0][0])

    # ---- reading, always through the ACL ---------------------------------------------------
    async def top_facts(self, principal: Principal, query_vector: list[float], k: int) -> list[FactHit]:
        """The k nearest facts, each once: a statement repeated in many chunks must not fill the list."""
        limit = 4 * k
        distinct: dict[tuple[str, str, str], dict[str, Any]] = {}
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            while True:
                await cur.execute(
                    self._sql(_TOP_FACTS), {**_acl(principal), "qvec": query_vector, "k": limit}
                )
                rows = await cur.fetchall()
                for r in rows:
                    distinct.setdefault(
                        (r["subject_id"], normalize_phrase(r["predicate"]), r["object_id"]), r
                    )
                if len(distinct) >= k or len(rows) < limit:
                    break
                limit *= 4
        return [
            FactHit(
                chunk_id=r["chunk_id"],
                triple=Triple(r["subject"], r["predicate"], r["object"]),
                subject_id=r["subject_id"],
                object_id=r["object_id"],
                score=float(r["score"]),
            )
            for r in list(distinct.values())[:k]
        ]

    async def visible_facts(self, principal: Principal) -> list[FactHit]:
        """Every fact the principal may read, with score 0. For showing a graph, not for search."""
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(self._sql(_ALL_FACTS), _acl(principal))
            rows = await cur.fetchall()
        return [
            FactHit(
                chunk_id=r["chunk_id"],
                triple=Triple(r["subject"], r["predicate"], r["object"]),
                subject_id=r["subject_id"],
                object_id=r["object_id"],
                score=0.0,
            )
            for r in rows
        ]

    async def subgraph(self, principal: Principal) -> SubGraph:
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(self._sql(_SUBGRAPH), _acl(principal))
            rows = await cur.fetchall()
        return SubGraph(
            fact_edges=[(a, b, float(w)) for kind, a, b, w in rows if kind == "fact"],
            synonym_edges=[(a, b, float(w)) for kind, a, b, w in rows if kind == "synonym"],
            mentions=[(a, b) for kind, a, b, _ in rows if kind == "mention"],
        )

    async def chunks(self, principal: Principal, chunk_ids: list[str]) -> list[tuple[Chunk, str]]:
        if not chunk_ids:
            return []
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(self._sql(_CHUNKS), {**_acl(principal), "ids": chunk_ids})
            rows = await cur.fetchall()
        return [(_chunk(r), r["source_name"]) for r in rows]
