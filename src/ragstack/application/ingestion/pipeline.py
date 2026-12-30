from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ragstack.application.config import ChunkingConfig
from ragstack.domain.models import AccessGrant, Chunk, Document, Job
from ragstack.domain.ports import ChunkRepository, DocumentParser, DocumentRepository, Embedder
from ragstack.domain.services import estimate_tokens

from .contextualizer import Contextualizer
from .graph_indexer import GraphIndexer

log = logging.getLogger(__name__)


@dataclass
class PreparedDocument:
    document: Document
    grants: list[AccessGrant]
    chunks: list[Chunk]
    vectors: list[list[float]]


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

    async def prepare(
        self,
        path: Path,
        tenant_id: str,
        grants: list[AccessGrant],
        metadata: dict[str, object] | None = None,
        document_id: str | None = None,
        source_name: str | None = None,
    ) -> PreparedDocument:
        parser = self._by_suffix.get(path.suffix.lower())
        if parser is None:
            raise ValueError(f"no parser for {path.suffix!r}")
        parsed = await parser.parse(path)
        drafts = parsed.chunks
        if self.config.contextual and self.contextualizer is not None:
            drafts = await self.contextualizer.run(parsed.full_text, drafts)

        document = Document(
            tenant_id=tenant_id,
            source_name=source_name or parsed.source_name,
            media_type=parsed.media_type,
            metadata={**parsed.metadata, **(metadata or {})},
        )
        if document_id is not None:  # the job chose it, so a second run replaces the first
            document.id = document_id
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
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            vectors += await self.embedder.embed_documents([c.indexed_text for c in batch])
        return PreparedDocument(document, grants, chunks, vectors)

    async def save(
        self,
        prepared: PreparedDocument,
        next_job: Job | None = None,
        finished_job: Job | None = None,
    ) -> None:
        await self.documents.add_with_chunks(
            prepared.document, prepared.grants, prepared.chunks, prepared.vectors, next_job, finished_job
        )

    async def ingest(
        self,
        path: Path,
        tenant_id: str,
        grants: list[AccessGrant],
        metadata: dict[str, object] | None = None,
    ) -> tuple[Document, int]:
        prepared = await self.prepare(path, tenant_id, grants, metadata)
        # Embed first (slow, can fail), save last (one transaction): a failure leaves nothing behind.
        facts = await self.graph.prepare(tenant_id, prepared.chunks) if self.graph is not None else None
        await self.save(prepared)
        if self.graph is not None and facts is not None:
            try:  # the document is already stored; without a graph its chunks are found by dense search
                await self.graph.save(tenant_id, facts)
            except Exception:
                log.exception(
                    "%s is stored and searchable, but its graph was not saved. Run `ragstack graph build "
                    "--tenant %s` to add it.",
                    prepared.document.source_name,
                    tenant_id,
                )
        return prepared.document, len(prepared.chunks)
