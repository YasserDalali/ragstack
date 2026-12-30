"""The graph is built before the document is saved (so a failure leaves nothing behind) and stored after it
(so a failure there leaves a searchable document without a graph)."""

from pathlib import Path

import pytest

from ragstack.application.ingestion import IngestionPipeline
from ragstack.domain.ports import GraphBatch
from tests.unit.application.test_ingestion_atomicity import FakeDocuments, FakeParser, FlakyEmbedder


class FakeGraph:
    def __init__(self, fail_prepare: bool = False, fail_save: bool = False) -> None:
        self.fail_prepare, self.fail_save = fail_prepare, fail_save
        self.prepared: list[int] = []
        self.saved: list[str] = []

    async def prepare(self, tenant_id, chunks):
        if self.fail_prepare:
            raise TimeoutError("llm down")
        self.prepared.append(len(chunks))
        return GraphBatch()

    async def save(self, tenant_id, batch):
        if self.fail_save:
            raise ConnectionError("db down")
        self.saved.append(tenant_id)


def pipeline(graph: FakeGraph, documents: FakeDocuments) -> IngestionPipeline:
    return IngestionPipeline([FakeParser(3)], FlakyEmbedder(), documents, chunks=None, graph=graph)  # type: ignore[arg-type]


async def test_graph_failure_before_save_stores_nothing():
    documents = FakeDocuments()
    with pytest.raises(TimeoutError):
        await pipeline(FakeGraph(fail_prepare=True), documents).ingest(Path("a.txt"), "t", [])
    assert documents.saved == []


async def test_graph_is_saved_after_the_document():
    documents, graph = FakeDocuments(), FakeGraph()
    await pipeline(graph, documents).ingest(Path("a.txt"), "t", [])
    assert graph.prepared == [3] and graph.saved == ["t"] and len(documents.saved) == 1


async def test_graph_save_failure_keeps_the_document_and_says_how_to_add_the_graph(caplog):
    documents = FakeDocuments()
    doc, n = await pipeline(FakeGraph(fail_save=True), documents).ingest(Path("a.txt"), "acme", [])
    assert n == 3 and len(documents.saved) == 1
    assert "ragstack graph build --tenant acme" in caplog.text
