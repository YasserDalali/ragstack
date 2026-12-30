"""Graph index for HippoRAG 2. Every read MUST apply the principal's ACL inside the query: a phrase,
fact or edge exists for a user only through a chunk that user can read."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ragstack.domain.models import Chunk, Principal


@dataclass(frozen=True)
class Triple:
    subject: str
    predicate: str
    object: str


@dataclass(frozen=True)
class IndexedFact:
    chunk_id: str
    triple: Triple
    subject_id: str
    object_id: str
    vector: list[float]


@dataclass(frozen=True)
class GraphBatch:
    """What indexing some chunks adds: facts, the phrases they mention (id -> text, vector), and the chunks
    that were read. A chunk can be read and hold no fact; one that is missing here still needs its graph."""

    facts: list[IndexedFact] = field(default_factory=list)
    phrases: dict[str, tuple[str, list[float]]] = field(default_factory=dict)
    chunk_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FactHit:
    chunk_id: str
    triple: Triple
    subject_id: str
    object_id: str
    score: float


@dataclass(frozen=True)
class SubGraph:
    """The part of the graph one user can see, as plain edges between phrase ids and chunk ids."""

    fact_edges: list[tuple[str, str, float]] = field(default_factory=list)  # phrase, phrase, #visible facts
    synonym_edges: list[tuple[str, str, float]] = field(default_factory=list)  # phrase, phrase, cosine
    mentions: list[tuple[str, str]] = field(default_factory=list)  # chunk id, phrase id


@runtime_checkable
class GraphStore(Protocol):
    async def add(self, tenant_id: str, batch: GraphBatch) -> None: ...

    async def pending(self, tenant_id: str, after: str, limit: int) -> list[Chunk]:
        """Live chunks with no graph yet, by id, starting after the given one."""
        ...

    async def top_facts(self, principal: Principal, query_vector: list[float], k: int) -> list[FactHit]: ...

    async def subgraph(self, principal: Principal) -> SubGraph: ...

    async def visible_facts(self, principal: Principal) -> list[FactHit]: ...  # every visible fact, score 0

    async def chunks(self, principal: Principal, chunk_ids: list[str]) -> list[tuple[Chunk, str]]:
        """(chunk, source name) for the ids the principal may read; the rest are dropped."""
        ...
