from __future__ import annotations

from ragstack.application.ingestion import GraphIndexer
from ragstack.domain.exceptions import PermanentJobError
from ragstack.domain.models import Job
from ragstack.domain.ports import ChunkRepository


class GraphJob:
    def __init__(self, chunks: ChunkRepository, graph: GraphIndexer) -> None:
        self.chunks = chunks
        self.graph = graph

    async def __call__(self, job: Job) -> None:
        chunks = await self.chunks.by_document(job.document_id)
        if not chunks:
            raise PermanentJobError(f"{job.id}: document {job.document_id} has no chunks to index")
        batch = await self.graph.prepare(job.tenant_id, chunks)
        await self.graph.save(job.tenant_id, batch)
