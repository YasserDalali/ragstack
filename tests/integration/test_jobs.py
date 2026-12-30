import pytest

from ragstack.domain.exceptions import PermanentJobError
from ragstack.domain.models import Job
from ragstack.infrastructure.repositories.jobs import PostgresQueue

pytestmark = pytest.mark.integration


def a_job(**kw: object) -> Job:
    return Job(lane="ingest", tenant_id="t", document_id="d", **kw)  # type: ignore[arg-type]


async def state(container, job_id: str, table: str = "ingest_jobs") -> tuple[str, int]:
    async with container.pool.connection() as conn:
        cur = await conn.execute(f"SELECT status, attempts FROM {table} WHERE id = %s", (job_id,))
        row = await cur.fetchone()
    assert row is not None
    return str(row[0]), int(row[1])


async def test_a_taken_job_runs_and_then_succeeds(container):
    queue = PostgresQueue(container.pool, poll=0.01)
    job = a_job()
    await queue.add(job)

    taken = await queue.take("ingest")
    assert taken.id == job.id and taken.attempts == 1
    assert (await state(container, job.id))[0] == "running"

    await queue.done(taken)
    assert (await state(container, job.id))[0] == "succeeded"


async def test_two_failures_wait_and_the_third_goes_to_the_dead_letter_queue(container):
    queue = PostgresQueue(container.pool, retry_cap=0, poll=0.01)
    job = a_job()
    await queue.add(job)

    for _ in range(2):
        await queue.fail(await queue.take("ingest"), RuntimeError("boom"))
        assert (await state(container, job.id))[0] == "queued"

    await queue.fail(await queue.take("ingest"), RuntimeError("boom"))
    assert (await state(container, job.id)) == ("dead", 3)


async def test_a_permanent_error_is_dead_after_one_try(container):
    queue = PostgresQueue(container.pool, poll=0.01)
    job = a_job()
    await queue.add(job)

    await queue.fail(await queue.take("ingest"), PermanentJobError("broken file"))
    assert (await state(container, job.id)) == ("dead", 1)


async def test_a_job_whose_heartbeat_stopped_is_taken_again(container):
    queue = PostgresQueue(container.pool, heartbeat_timeout=0, retry_cap=0, poll=0.01)
    job = a_job()
    await queue.add(job)

    assert (await queue.take("ingest")).id == job.id
    again = await queue.take("ingest")
    assert again.id == job.id and again.attempts == 2


async def test_an_upload_job_stores_its_document_once_however_often_it_runs(container, tenant, corpus_dir):
    path = corpus_dir / "public" / "employee-handbook.md"
    job = await container.enqueue_ingest(
        tenant, path.name, path.suffix, path.read_bytes(), [], [], everyone=True
    )
    assert (await state(container, job.id))[0] == "queued"

    await container.ingest_job(job)
    await container.ingest_job(job)

    assert (await state(container, job.id))[0] == "succeeded"
    document = await container.documents.get(tenant, job.document_id)
    assert document is not None and document.source_name == path.name
    assert await container.chunks.count(tenant) == 4


async def test_an_ingest_queues_its_graph_job_in_the_same_transaction(container, tenant, corpus_dir):
    container.config.graph.enabled = True
    path = corpus_dir / "public" / "employee-handbook.md"
    job = await container.enqueue_ingest(
        tenant, path.name, path.suffix, path.read_bytes(), [], [], everyone=True
    )

    await container.ingest_job(job)

    async with container.pool.connection() as conn:
        cur = await conn.execute(
            "SELECT document_id, status FROM graph_jobs WHERE document_id = %s", (job.document_id,)
        )
        rows = await cur.fetchall()
    assert rows == [(job.document_id, "queued")]
