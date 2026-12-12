"""A failure while saving chunks must roll back the document too (one transaction)."""

import psycopg
import pytest

from ragstack.domain.models import AccessGrant, Chunk, Document, PrincipalType

pytestmark = pytest.mark.integration


async def test_failed_chunk_insert_rolls_back_document_and_grants(container, tenant):
    doc = Document(tenant_id=tenant, source_name="a.txt", media_type="text/plain")
    grants = [AccessGrant(document_id=doc.id, principal_type=PrincipalType.EVERYONE)]
    dim = container.embedder.dimension
    dup = Chunk(index=0, text="x", document_id=doc.id)
    chunks = [dup, dup]  # same primary key twice: the 2nd insert fails

    with pytest.raises(psycopg.errors.UniqueViolation):
        await container.documents.add_with_chunks(doc, grants, chunks, [[0.0] * dim] * 2)

    assert await container.documents.get(tenant, doc.id) is None
    assert await container.chunks.count(tenant) == 0
