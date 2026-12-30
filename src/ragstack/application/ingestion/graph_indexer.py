"""Chunks → OpenIE triples → embedded facts and phrases, ready for a GraphStore.
`prepare` is slow and can fail but writes nothing; `save` runs after the document is stored; `build` does
both for chunks that have no graph yet."""

from __future__ import annotations

import asyncio
import logging

from ragstack.application.observer import Observer
from ragstack.domain.models import Chunk
from ragstack.domain.ports import Embedder, GraphBatch, GraphStore, IndexedFact, Triple
from ragstack.domain.services.graph import normalize_phrase, phrase_id

from .openie import OpenIE

log = logging.getLogger(__name__)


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

    async def _extract(self, chunk: Chunk) -> list[Triple] | None:
        async with self._slots:
            return await self.openie.extract(chunk.text)

    async def _extract_or_skip(self, chunks: list[Chunk]) -> list[list[Triple] | None]:
        """A chunk the provider refuses must not hold up the others: it is logged and stays pending."""
        replies = await asyncio.gather(*(self._extract(c) for c in chunks), return_exceptions=True)
        for chunk, reply in zip(chunks, replies, strict=True):
            if isinstance(reply, BaseException):
                log.warning("chunk %s: %s: %s", chunk.id, type(reply).__name__, reply)
        return [None if isinstance(r, BaseException) else r for r in replies]

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors += await self.embedder.embed_documents(texts[i : i + self.batch_size])
        return vectors

    async def prepare(self, tenant_id: str, chunks: list[Chunk]) -> GraphBatch:
        return await self._embed_facts(
            tenant_id, chunks, await asyncio.gather(*(self._extract(c) for c in chunks))
        )

    async def _embed_facts(
        self, tenant_id: str, chunks: list[Chunk], per_chunk: list[list[Triple] | None]
    ) -> GraphBatch:
        seen: set[tuple[str, str, str, str]] = set()
        pending: list[tuple[str, Triple, str, str]] = []  # chunk id, triple, subject id, object id
        phrase_text: dict[str, str] = {}
        read = [c.id for c, triples in zip(chunks, per_chunk, strict=True) if triples is not None]
        for chunk, triples in zip(chunks, per_chunk, strict=True):
            for t in triples or []:
                s, o = phrase_id(tenant_id, t.subject), phrase_id(tenant_id, t.object)
                key = (chunk.id, s, t.predicate.casefold(), o)
                if key in seen:
                    continue
                seen.add(key)
                pending.append((chunk.id, t, s, o))
                # not the wording of whoever came first: that could be a document the asking user cannot
                # read, and its vector would decide which synonym edges they get
                phrase_text[s], phrase_text[o] = normalize_phrase(t.subject), normalize_phrase(t.object)
        if not pending:
            self._report(0, 0)
            return GraphBatch(chunk_ids=read)
        fact_vecs = await self._embed([f"{t.subject} {t.predicate} {t.object}" for _, t, _, _ in pending])
        ids = list(phrase_text)
        phrase_vecs = await self._embed([phrase_text[i] for i in ids])
        self._report(len(pending), len(ids))
        facts = [IndexedFact(cid, t, s, o, v) for (cid, t, s, o), v in zip(pending, fact_vecs, strict=True)]
        phrases = {i: (phrase_text[i], v) for i, v in zip(ids, phrase_vecs, strict=True)}
        return GraphBatch(facts, phrases, read)

    def _report(self, facts: int, phrases: int) -> None:
        if self.observer:
            self.observer("embedded", {"facts": facts, "phrases": phrases})

    async def save(self, tenant_id: str, batch: GraphBatch) -> None:
        if batch.chunk_ids:
            await self.store.add(tenant_id, batch)

    async def build(self, tenant_id: str, batch_size: int = 32) -> tuple[int, int]:
        """Index every chunk of the tenant that has no graph, batch by batch, so a stopped run resumes.
        Returns (chunks indexed, chunks that failed). Stops at a full batch of failures: that is a provider
        that is down, and the rest would fail the same way."""
        done = failed = 0
        after = ""
        while chunks := await self.store.pending(tenant_id, after, batch_size):
            batch = await self._embed_facts(tenant_id, chunks, await self._extract_or_skip(chunks))
            await self.save(tenant_id, batch)
            done += len(batch.chunk_ids)
            failed += len(chunks) - len(batch.chunk_ids)
            if not batch.chunk_ids and len(chunks) == batch_size:
                break
            after = chunks[-1].id
        return done, failed
