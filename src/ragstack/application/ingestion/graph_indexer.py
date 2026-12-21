"""Chunks → OpenIE triples → embedded facts and phrases, ready for a GraphStore.
`prepare` is slow and can fail but writes nothing; `save` runs after the document is stored."""

from __future__ import annotations

import asyncio

from ragstack.application.observer import Observer
from ragstack.domain.models import Chunk
from ragstack.domain.ports import Embedder, GraphBatch, GraphStore, IndexedFact, Triple
from ragstack.domain.services.graph import phrase_id

from .openie import OpenIE


class GraphIndexer:
    def __init__(
        self,
        openie: OpenIE,
        embedder: Embedder,
        store: GraphStore,
        batch_size: int = 64,
        concurrency: int = 8,
        observer: Observer | None = None,
    ) -> None:
        self.openie = openie
        self.embedder = embedder
        self.store = store
        self.batch_size = batch_size
        self.observer = observer
        self._slots = asyncio.Semaphore(concurrency)

    async def _extract(self, chunk: Chunk) -> list[Triple]:
        async with self._slots:
            return await self.openie.extract(chunk.text)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors += await self.embedder.embed_documents(texts[i : i + self.batch_size])
        return vectors

    async def prepare(self, tenant_id: str, chunks: list[Chunk]) -> GraphBatch:
        per_chunk = await asyncio.gather(*(self._extract(c) for c in chunks))
        seen: set[tuple[str, str, str, str]] = set()
        pending: list[tuple[str, Triple, str, str]] = []  # chunk id, triple, subject id, object id
        phrase_text: dict[str, str] = {}
        for chunk, triples in zip(chunks, per_chunk, strict=True):
            for t in triples:
                s, o = phrase_id(tenant_id, t.subject), phrase_id(tenant_id, t.object)
                key = (chunk.id, s, t.predicate.casefold(), o)
                if key in seen:
                    continue
                seen.add(key)
                pending.append((chunk.id, t, s, o))
                phrase_text.setdefault(s, t.subject)
                phrase_text.setdefault(o, t.object)
        if not pending:
            if self.observer:
                self.observer("embedded", {"facts": 0, "phrases": 0})
            return GraphBatch()
        fact_vecs = await self._embed([f"{t.subject} {t.predicate} {t.object}" for _, t, _, _ in pending])
        ids = list(phrase_text)
        phrase_vecs = await self._embed([phrase_text[i] for i in ids])
        if self.observer:
            self.observer("embedded", {"facts": len(pending), "phrases": len(ids)})
        facts = [IndexedFact(cid, t, s, o, v) for (cid, t, s, o), v in zip(pending, fact_vecs, strict=True)]
        return GraphBatch(facts, {i: (phrase_text[i], v) for i, v in zip(ids, phrase_vecs, strict=True)})

    async def save(self, tenant_id: str, batch: GraphBatch) -> None:
        if batch.facts:
            await self.store.add(tenant_id, batch)
