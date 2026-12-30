"""Hybrid retrieval, step by step, plus a 2D map of the documents a user may read.

The map is fitted on what the user can see and nothing else, so a document they may not read cannot
shape where the visible ones sit. Every step is an event, as in the graph lab."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from ragstack.domain.models import RetrievedChunk
from ragstack.domain.ports import Reranker, SearchHit
from ragstack.domain.services import reciprocal_rank_fusion
from ragstack.infrastructure.repositories.search import VISIBLE_CTE

from . import projection
from .audit import Event, audit_hybrid
from .lab import QA_K, Emit, Hidden, Lab, Meter, _evidence, grade_and_answer

_POINTS = (
    "WITH "
    + VISIBLE_CTE
    + """
SELECT c.id, v.source_name, c.text, c.idx, c.token_count, e.embedding
FROM __EMB__ e JOIN chunks c ON c.id = e.chunk_id JOIN visible v ON v.id = c.document_id
ORDER BY c.id"""
)
_TEXT = 220
Placed = tuple[projection.Projection, list[dict[str, Any]]]


# This lab shows hybrid search, so both lists are on whatever the server config says (the graph config
# turns keyword search off).
K = 100


class HybridLab:
    def __init__(self, lab: Lab, cache: dict[str, tuple[frozenset[str], Placed]]) -> None:
        self.lab, self.c = lab, lab.c
        self._cache = cache  # shared across requests: fitting UMAP takes seconds

    def _title(self, source: str) -> str:
        return next((d.title for d in self.lab.sample.docs if d.name == source), source)

    def _acl(self, source: str) -> str:
        return next((d.acl for d in self.lab.sample.docs if d.name == source), "")

    # ---- the map -------------------------------------------------------------------------------
    async def _placed(self, user: str) -> Placed | None:
        c = self.c
        principal = await c.access.resolve(self.lab.sample.tenant, user)
        rows = await self.lab.rows(
            _POINTS.replace("__EMB__", c.embedding_table),
            {"tenant": principal.tenant_id, "user": principal.user_id, "groups": list(principal.group_ids)},
        )
        if not rows:
            return None
        ids = frozenset(r["id"] for r in rows)
        key = f"{principal.tenant_id}/{user}"
        hit = self._cache.get(key)
        if hit and hit[0] == ids:
            return hit[1]
        proj = await asyncio.to_thread(projection.fit, [r["embedding"].to_numpy() for r in rows])
        nodes = [
            {
                "id": r["id"],
                "source": r["source_name"],
                "label": self._title(r["source_name"]),
                "text": r["text"],
                "index": r["idx"],
                "tokens": r["token_count"],
                "acl": self._acl(r["source_name"]),
                "x": round(float(proj.coords[i][0]), 4),
                "y": round(float(proj.coords[i][1]), 4),
            }
            for i, r in enumerate(rows)
        ]
        self._cache[key] = (ids, (proj, nodes))
        return proj, nodes

    async def map(self, user: str) -> dict[str, Any]:
        total = (await self.lab.state())["chunks"]
        placed = await self._placed(user)
        if placed is None:
            return {"method": "none", "nodes": [], "hidden": total}
        proj, nodes = placed
        return {"method": proj.method, "nodes": nodes, "hidden": max(0, int(total) - len(nodes))}

    # ---- a question ----------------------------------------------------------------------------
    @staticmethod
    def _rows(hits: list[SearchHit], rank: str, score: str, limit: int) -> list[dict[str, Any]]:
        ranked = sorted((h for h in hits if getattr(h, rank) is not None), key=lambda h: getattr(h, rank))
        return [
            {
                "chunk": h.chunk.id,
                "source": h.source_name,
                "rank": getattr(h, rank),
                "score": round(float(getattr(h, score)), 4),
                "text": h.chunk.text[:_TEXT],
            }
            for h in ranked[:limit]
        ]

    @staticmethod
    def _fused(items: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "chunk": rc.chunk.id,
                "source": rc.source_name,
                "rrf": round(rc.scores.rrf or 0.0, 5),
                "rerank": None if rc.scores.rerank is None else round(rc.scores.rerank, 4),
                "dense_rank": rc.scores.dense_rank,
                "sparse_rank": rc.scores.sparse_rank,
                "text": rc.chunk.text[:_TEXT],
            }
            for rc in items
        ]

    def query(
        self, user: str, question: str, answer: bool = True, compare: bool = True
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        async def work(emit: Emit) -> None:
            c, t, cfg = self.c, self.lab.sample.tenant, self.c.config.search
            principal = await c.access.resolve(t, user)
            emit("start", {"user": user, "groups": sorted(principal.group_ids), "question": question})
            meter = Meter(c.llm)
            events: list[Event] = []

            def observe(step: str, payload: dict[str, Any]) -> None:
                events.append((step, emit(step, payload)))

            placed = await self._placed(user)
            vector = await c.embedder.embed_query(question)
            point = placed[0].place(vector) if placed else None
            observe("map", {"ids": [n["id"] for n in placed[1]] if placed else [], "point": point})
            observe("embed", {"dim": len(vector), "point": point})

            hits = await c.hybrid.search(principal, question, vector, K, K)
            observe("dense", {"hits": self._rows(hits, "dense_rank", "dense_score", K)})
            observe("sparse", {"hits": self._rows(hits, "sparse_rank", "sparse_score", K)})
            fused = self._fuse(hits)
            observe("fuse", {"k": cfg.rrf_k, "chunks": self._fused(fused[:20])})
            fused = await self._rerank(question, fused)
            observe("rerank", {"enabled": self._reranker is not None, "chunks": self._fused(fused[:10])})

            top = fused[:QA_K]
            observe("result", {"chunks": self._fused(top)})
            if answer:
                evidence = [_evidence(h) for h in hits if h.chunk.id in {r.chunk.id for r in top}]
                evidence.sort(key=lambda e: [r.chunk.id for r in top].index(e.chunk.id))
                await grade_and_answer(c, meter, question, evidence, observe)

            hidden = await self.lab.hidden_from(principal, events)
            checks = audit_hybrid(events, hidden.chunks)
            emit(
                "audit",
                {
                    "checks": checks,
                    "leaks": sum(x["count"] for x in checks),
                    "hidden_documents": hidden.documents,
                },
            )
            run_ms = events[-1][1]["t_ms"] if events else 0
            emit(
                "summary",
                {
                    "total_ms": run_ms,
                    "steps": {s: p["dt_ms"] for s, p in events},
                    **meter.snapshot(),
                },
            )
            if compare:
                await self._compare(emit, question, vector, hidden)

        return self.lab._stream(work)

    def _fuse(self, hits: list[SearchHit]) -> list[RetrievedChunk]:
        fused = reciprocal_rank_fusion([("q", hits)], k=self.c.config.search.rrf_k)
        return sorted(fused, key=lambda r: -(r.scores.rrf or 0.0))

    @property
    def _reranker(self) -> Reranker | None:
        return self.c.reranker if self.c.config.search.rerank else None

    async def _rerank(self, question: str, fused: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if self._reranker is None or not fused:
            return fused
        head = fused[: self.c.config.search.rerank_top_n]
        scores = await self._reranker.score(question, [rc.chunk.indexed_text for rc in head])
        for rc, s in zip(head, scores, strict=True):
            rc.scores.rerank = s
        return sorted(head, key=lambda rc: rc.scores.rerank or 0.0, reverse=True)

    async def _compare(self, emit: Emit, question: str, vector: list[float], hidden: Hidden) -> None:
        """The same question as an unrestricted reader: which of its top documents did the ACL withhold?"""
        if not hidden.documents:
            emit("compare", {"same_as_all": True, "withheld": [], "oracle": []})
            return
        reader, chunks, _ = await self.lab.unrestricted()
        full = await self._rerank(question, self._fuse(await chunks.search(reader, question, vector, K, K)))
        rows = [
            {"chunk": r.chunk.id, "source": r.source_name, "rank": i, "text": r.chunk.text[:200]}
            for i, r in enumerate(full[:QA_K], 1)
        ]
        withheld = [r for r in rows if r["chunk"] in hidden.chunks]
        emit("compare", {"same_as_all": False, "oracle": rows, "withheld": withheld})
