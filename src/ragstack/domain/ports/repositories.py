from __future__ import annotations

from typing import Protocol, runtime_checkable

from ragstack.domain.models import AccessGrant, Chunk, Document, EvalRun, Job, Principal, Trace


@runtime_checkable
class DocumentRepository(Protocol):
    async def add_with_chunks(
        self,
        document: Document,
        grants: list[AccessGrant],
        chunks: list[Chunk],
        embeddings: list[list[float]],
        next_job: Job | None = None,
        finished_job: Job | None = None,
    ) -> None:
        """Replaces the document and saves the aggregate atomically: all of it or none of it."""
        ...

    async def get(self, tenant_id: str, document_id: str) -> Document | None: ...
    async def list(self, tenant_id: str, limit: int = 100) -> list[Document]: ...
    async def soft_delete(self, tenant_id: str, document_id: str) -> bool: ...


@runtime_checkable
class ChunkRepository(Protocol):
    async def get_many(self, chunk_ids: list[str]) -> list[Chunk]: ...
    async def siblings(self, chunk: Chunk, window: int) -> list[Chunk]: ...
    async def by_document(self, document_id: str) -> list[Chunk]: ...
    async def count(self, tenant_id: str) -> int: ...


@runtime_checkable
class AccessRepository(Protocol):
    """Resolves principals from the database. Group membership never comes from the request."""

    async def resolve(self, tenant_id: str, user_id: str) -> Principal: ...
    async def ensure_user(self, tenant_id: str, user_id: str, group_ids: list[str]) -> None: ...
    async def grant(self, grant: AccessGrant) -> None: ...
    async def revoke(self, grant: AccessGrant) -> None: ...


@runtime_checkable
class AuditRepository(Protocol):
    async def record(self, principal: Principal, trace: Trace, shown_chunk_ids: list[str]) -> None: ...
    async def exposures(self, tenant_id: str, document_id: str) -> list[dict[str, object]]: ...


@runtime_checkable
class EvalRepository(Protocol):
    async def save(self, run: EvalRun) -> None: ...
    async def list(self, limit: int = 20) -> list[EvalRun]: ...
