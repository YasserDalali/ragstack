"""GraphStore on Postgres. Every read starts from the same `visible` CTE as hybrid search, so a fact,
phrase, edge or chunk reaches a user only through a chunk of a document that user can read."""

from __future__ import annotations

from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from ragstack.domain.models import Chunk, Principal
from ragstack.domain.ports.graph import FactHit, GraphBatch, SubGraph, Triple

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
SELECT f.chunk_id, f.subject_id, f.object_id, s.text AS subject, f.predicate, o.text AS object,
       1 - (f.embedding <=> %(qvec)s::vector) AS score
FROM graph_facts f
JOIN chunks c ON c.id = f.chunk_id
JOIN visible v ON v.id = c.document_id
JOIN graph_phrases s ON s.id = f.subject_id
JOIN graph_phrases o ON o.id = f.object_id
ORDER BY f.embedding <=> %(qvec)s::vector
LIMIT %(k)s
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
FROM graph_synonyms y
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

# New phrases only: nearest neighbours among the tenant's phrases, kept above the threshold. A phrase of
# two or fewer letters/digits is skipped, as in the reference code. Pairs are stored once (a < b).
_SYNONYMS = """
INSERT INTO graph_synonyms (a, b, score)
SELECT LEAST(p.id, n.id), GREATEST(p.id, n.id), n.score
FROM graph_phrases p
CROSS JOIN LATERAL (
    SELECT q.id, 1 - (q.embedding <=> p.embedding) AS score
    FROM graph_phrases q
    WHERE q.tenant_id = p.tenant_id AND q.id <> p.id
      AND char_length(regexp_replace(q.text, '[^A-Za-z0-9]', '', 'g')) > 2
    ORDER BY q.embedding <=> p.embedding
    LIMIT %(k)s
) n
WHERE p.id = ANY(%(ids)s)
  AND char_length(regexp_replace(p.text, '[^A-Za-z0-9]', '', 'g')) > 2
  AND n.score >= %(threshold)s
ON CONFLICT (a, b) DO UPDATE SET score = GREATEST(graph_synonyms.score, EXCLUDED.score)
"""


def _acl(principal: Principal) -> dict[str, Any]:
    return {"tenant": principal.tenant_id, "user": principal.user_id, "groups": list(principal.group_ids)}


_GRAPH_MODEL = "SELECT model FROM graph_embedder"
_MISMATCH = (
    "graph vectors were built by {0} and this process embeds with {1}: "
    "re-ingest the corpus with the graph enabled before searching it"
)


class PostgresGraph:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        synonym_threshold: float = 0.8,
        synonym_k: int = 20,
        embedder: str = "",
    ) -> None:
        self.pool = pool
        self.synonym_threshold = synonym_threshold
        self.synonym_k = synonym_k
        self.embedder = embedder

    async def add(self, tenant_id: str, batch: GraphBatch) -> None:
        phrases = [(pid, tenant_id, text, vec) for pid, (text, vec) in batch.phrases.items()]
        facts = [(f.chunk_id, f.subject_id, f.triple.predicate, f.object_id, f.vector) for f in batch.facts]
        async with self.pool.connection() as conn, conn.cursor() as cur:  # one transaction
            await cur.execute(
                "INSERT INTO graph_embedder (id, model) VALUES (1, %s) ON CONFLICT (id) DO NOTHING",
                (self.embedder,),
            )
            await cur.execute(_GRAPH_MODEL)
            built_with = (await cur.fetchone())[0]  # type: ignore[index]
            if built_with != self.embedder:
                raise RuntimeError(_MISMATCH.format(built_with, self.embedder))
            await cur.executemany(
                "INSERT INTO graph_phrases (id, tenant_id, text, embedding) VALUES (%s,%s,%s,%s) "
                "ON CONFLICT (id) DO NOTHING",
                phrases,
            )
            await cur.executemany(
                "INSERT INTO graph_facts (chunk_id, subject_id, predicate, object_id, embedding) "
                "VALUES (%s,%s,%s,%s,%s)",
                facts,
            )
            await cur.execute(
                _SYNONYMS,
                {"k": self.synonym_k, "ids": list(batch.phrases), "threshold": self.synonym_threshold},
            )

    async def top_facts(self, principal: Principal, query_vector: list[float], k: int) -> list[FactHit]:
        async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(_GRAPH_MODEL)
            built = await cur.fetchone()
            if built is not None and built["model"] != self.embedder:
                raise RuntimeError(_MISMATCH.format(built["model"], self.embedder))
            await cur.execute(_TOP_FACTS, {**_acl(principal), "qvec": query_vector, "k": k})
            rows = await cur.fetchall()
        return [
            FactHit(
                chunk_id=r["chunk_id"],
                triple=Triple(r["subject"], r["predicate"], r["object"]),
                subject_id=r["subject_id"],
                object_id=r["object_id"],
                score=float(r["score"]),
            )
            for r in rows
        ]

    async def subgraph(self, principal: Principal) -> SubGraph:
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(_SUBGRAPH, _acl(principal))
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
            await cur.execute(_CHUNKS, {**_acl(principal), "ids": chunk_ids})
            rows = await cur.fetchall()
        return [(_chunk(r), r["source_name"]) for r in rows]
