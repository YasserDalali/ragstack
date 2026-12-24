from __future__ import annotations

import logging
from pathlib import Path

from ragstack.application.config import ChunkingConfig
from ragstack.domain.models import AccessGrant, Chunk, Document
from ragstack.domain.ports import ChunkRepository, DocumentParser, DocumentRepository, Embedder
from ragstack.domain.services import estimate_tokens

from .contextualizer import Contextualizer
from .graph_indexer import GraphIndexer

log = logging.getLogger(__name__)


class IngestionPipeline:
    """parse → (contextualize) → embed all → store document + chunks atomically."""

    def __init__(
        self,
        parsers: list[DocumentParser],
        embedder: Embedder,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        contextualizer: Contextualizer | None = None,
        config: ChunkingConfig | None = None,
        batch_size: int = 64,
        graph: GraphIndexer | None = None,
    ) -> None:
        self._by_suffix = {s: p for p in parsers for s in p.suffixes}
        self.embedder = embedder
        self.documents = documents
        self.chunks = chunks
        self.contextualizer = contextualizer
        self.config = config or ChunkingConfig()
        self.batch_size = batch_size
        self.graph = graph

    @property
    def supported_suffixes(self) -> frozenset[str]:
        return frozenset(self._by_suffix)

    async def ingest(
        self,
        path: Path,
        tenant_id: str,
        grants: list[AccessGrant],
        metadata: dict[str, object] | None = None,
    ) -> tuple[Document, int]:
        parser = self._by_suffix.get(path.suffix.lower())
        if parser is None:
            raise ValueError(f"no parser for {path.suffix!r}")
        parsed = await parser.parse(path)
        existing = await self.documents.find_by_source(tenant_id, parsed.source_name)
        if existing is not None:
            log.warning("%s is already in %s; ingested once", parsed.source_name, tenant_id)
            return existing, 0
        drafts = parsed.chunks
        if self.config.contextual and self.contextualizer is not None:
            drafts = await self.contextualizer.run(parsed.full_text, drafts)

        document = Document(
            tenant_id=tenant_id,
            source_name=parsed.source_name,
            media_type=parsed.media_type,
            metadata={**parsed.metadata, **(metadata or {})},
        )
        grants = [
            AccessGrant(
                document_id=document.id,
                principal_type=g.principal_type,
                principal_id=g.principal_id,
            )
            for g in grants
        ]
        if not grants:
            log.warning(
                "%s ingested with an empty ACL: nobody can retrieve it (deny by default)",
                parsed.source_name,
            )

        chunks = [
            Chunk(
                **d.model_dump(),
                document_id=document.id,
                token_count=estimate_tokens(d.indexed_text),
            )
            for d in drafts
        ]
        # Embed first (slow, can fail), save last (one transaction): a failure leaves nothing behind.
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            vectors += await self.embedder.embed_documents([c.indexed_text for c in batch])
        facts = await self.graph.prepare(tenant_id, chunks) if self.graph is not None else None
        if facts is not None and not facts.facts:
            log.warning(
                "%s has no graph facts; its chunks are reachable by dense search only", parsed.source_name
            )
        await self.documents.add_with_chunks(document, grants, chunks, vectors)
        if self.graph is not None and facts is not None:
            try:  # the document is already stored; without a graph its chunks are found by dense search
                await self.graph.save(tenant_id, facts)
            except Exception:
                log.exception("graph indexing failed for %s; chunks stay searchable without it", document.id)
        return document, len(chunks)
