"""Ingestion is all-or-nothing: embed everything first, then save the document and its chunks together."""

from pathlib import Path

import pytest

from ragstack.application.ingestion import IngestionPipeline
from ragstack.domain.models import AccessGrant, Chunk, ChunkDraft, Document, PrincipalType
from ragstack.domain.ports import ParsedDocument


class FakeParser:
    suffixes = frozenset({".txt"})

    def __init__(self, n_chunks: int) -> None:
        self.n = n_chunks

    async def parse(self, path: Path) -> ParsedDocument:
        drafts = [ChunkDraft(index=i, text=f"chunk {i}") for i in range(self.n)]
        return ParsedDocument(source_name=path.name, media_type="text/plain", chunks=drafts, full_text="")


class FlakyEmbedder:
    name, dimension = "fake", 2

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls, self.fail_on_call = 0, fail_on_call

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise TimeoutError("embedder down")
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeDocuments:
    """Records what reached 'the database'. One call = one transaction."""

    def __init__(self) -> None:
        self.saved: list[tuple[Document, list[AccessGrant], list[Chunk], list[list[float]]]] = []
        self.existing: Document | None = None

    async def find_by_source(self, tenant_id: str, source_name: str) -> Document | None:
        return self.existing

    async def add_with_chunks(self, document, grants, chunks, embeddings) -> None:
        self.saved.append((document, grants, chunks, embeddings))


def make_pipeline(embedder: FlakyEmbedder, documents: FakeDocuments, n_chunks: int = 5) -> IngestionPipeline:
    return IngestionPipeline(
        [FakeParser(n_chunks)],
        embedder,
        documents,
        chunks=None,
        batch_size=2,  # type: ignore[arg-type]
    )


async def test_embedder_failure_saves_nothing():
    documents = FakeDocuments()
    pipeline = make_pipeline(FlakyEmbedder(fail_on_call=2), documents)  # 5 chunks, batch 2 -> 3 batches

    with pytest.raises(TimeoutError):
        await pipeline.ingest(Path("a.txt"), "t1", [])

    assert documents.saved == []


async def test_success_saves_document_grants_and_all_chunks_once():
    documents, embedder = FakeDocuments(), FlakyEmbedder()
    pipeline = make_pipeline(embedder, documents)
    grant = AccessGrant(document_id="", principal_type=PrincipalType.USER, principal_id="erin")

    doc, n = await pipeline.ingest(Path("a.txt"), "t1", [grant])

    assert n == 5 and embedder.calls == 3  # still embedded in batches
    [(saved_doc, grants, chunks, vectors)] = documents.saved  # but saved in ONE call
    assert saved_doc.id == doc.id
    assert [g.document_id for g in grants] == [doc.id]
    assert [c.index for c in chunks] == [0, 1, 2, 3, 4]
    assert all(c.document_id == doc.id for c in chunks) and len(vectors) == 5


async def test_a_document_already_in_the_tenant_is_not_ingested_again():
    documents, embedder = FakeDocuments(), FlakyEmbedder()
    documents.existing = Document(tenant_id="t1", source_name="a.txt", media_type="text/plain")

    doc, n = await make_pipeline(embedder, documents).ingest(Path("a.txt"), "t1", [])

    assert n == 0 and embedder.calls == 0 and documents.saved == [] and doc.id == documents.existing.id
