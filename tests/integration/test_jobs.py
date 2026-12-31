import pytest

from ragstack.domain.exceptions import JobLost, PermanentJobError
from ragstack.domain.models import Job
from ragstack.infrastructure.repositories.jobs import PostgresQueue

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def empty_lanes(container):
    """`take` picks the oldest job of a lane, so jobs left by an earlier test must go first."""
    async with container.pool.connection() as conn:
        await conn.execute("DELETE FROM ingest_jobs")
        await conn.execute("DELETE FROM graph_jobs")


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

    queue = PostgresQueue(container.pool, heartbeat_timeout=0, retry_cap=0, poll=0.01)
    first = await queue.take("ingest")
    await container.ingest_job(first)
    async with container.pool.connection() as conn:  # as if the row was never marked, so it runs again
        await conn.execute("UPDATE ingest_jobs SET status = 'queued' WHERE id = %s", (job.id,))
    await container.ingest_job(await queue.take("ingest"))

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

    await container.ingest_job(await PostgresQueue(container.pool, poll=0.01).take("ingest"))

    async with container.pool.connection() as conn:
        cur = await conn.execute(
            "SELECT document_id, status FROM graph_jobs WHERE document_id = %s", (job.document_id,)
        )
        rows = await cur.fetchall()
    assert rows == [(job.document_id, "queued")]


@pytest.mark.parametrize("same_process", [False, True])
async def test_a_worker_that_lost_its_job_cannot_change_it(container, same_process):
    queue = PostgresQueue(container.pool, heartbeat_timeout=0, retry_cap=0, poll=0.01)
    other = queue if same_process else PostgresQueue(container.pool, heartbeat_timeout=0, retry_cap=0)
    job = a_job()
    await queue.add(job)

    stale = await queue.take("ingest")
    current = await other.take("ingest")

    await queue.done(stale)
    assert (await state(container, job.id)) == ("running", 2)
    await queue.fail(stale, PermanentJobError("late"))
    assert (await state(container, job.id)) == ("running", 2)

    await other.done(current)
    assert (await state(container, job.id)) == ("succeeded", 2)


async def test_a_lost_job_saves_nothing(container, tenant, corpus_dir):
    path = corpus_dir / "public" / "employee-handbook.md"
    job = await container.enqueue_ingest(
        tenant, path.name, path.suffix, path.read_bytes(), [], [], everyone=True
    )
    queue = PostgresQueue(container.pool, heartbeat_timeout=0, retry_cap=0, poll=0.01)
    stale = await queue.take("ingest")
    await queue.take("ingest")

    with pytest.raises(JobLost):
        await container.ingest_job(stale)

    assert await container.documents.get(tenant, job.document_id) is None
    assert (await state(container, job.id))[0] == "running"
