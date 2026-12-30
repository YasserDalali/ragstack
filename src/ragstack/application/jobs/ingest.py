from __future__ import annotations

from pathlib import Path

from ragstack.application.ingestion import IngestionPipeline
from ragstack.domain.exceptions import PermanentJobError
from ragstack.domain.models import Job


class IngestJob:
    def __init__(self, pipeline: IngestionPipeline, graph: bool) -> None:
        self.pipeline = pipeline
        self.graph = graph

    async def __call__(self, job: Job) -> None:
        path = Path(job.path)
        if not path.is_file():
            raise PermanentJobError(f"{job.id}: {path} is gone, so this upload cannot be read again")
        prepared = await self.pipeline.prepare(
            path,
            job.tenant_id,
            job.grants,
            document_id=job.document_id,
            source_name=job.source_name,
        )
        next_job = (
            Job(
                lane="graph",
                tenant_id=job.tenant_id,
                document_id=job.document_id,
                source_name=job.source_name,
            )
            if self.graph
            else None
        )
        await self.pipeline.save(prepared, next_job, job)
