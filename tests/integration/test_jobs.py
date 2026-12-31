import asyncio

import pytest

from ragstack.domain.exceptions import PermanentJobError
from ragstack.domain.models import Job
from ragstack.infrastructure.queue import PostgresQueue, Workers, enqueue

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def empty_queue(container):
    """A worker takes any waiting job, so jobs left by an earlier test must go first."""
    async with container.pool.connection() as conn:
        await conn.execute("DELETE FROM procrastinate_jobs")


def a_job(**kw: object) -> Job:
    return Job(lane="ingest", tenant_id="t", document_id="d", **kw)  # type: ignore[arg-type]


async def rows(container, queue: str = "ingest") -> list[tuple[str, int]]:
    async with container.pool.connection() as conn:
        cur = await conn.execute(
            "SELECT status::text, attempts FROM procrastinate_jobs WHERE queue_name = %s", (queue,)
        )
        return [(str(r[0]), int(r[1])) for r in await cur.fetchall()]


async def drain(workers: Workers) -> None:
    """Runs what is due now, then returns."""
    await workers.app.run_worker_async(queues=["ingest"], wait=False, install_signal_handlers=False)


async def make_due(container) -> None:
    async with container.pool.connection() as conn:
        await conn.execute("UPDATE procrastinate_jobs SET scheduled_at = NULL")


@pytest.mark.parametrize(("error", "runs"), [(None, 1), (RuntimeError, 3), (PermanentJobError, 1)])
async def test_a_job_is_retried_unless_it_succeeds_or_cannot(container, error, runs):
    seen: list[Job] = []

    async def handler(job: Job) -> None:
        seen.append(job)
        if error:
            raise error("boom")

    workers = Workers(container.pool, {"ingest": (handler, 1)})
    await workers.app.open_async(container.pool)
    job = a_job()
    await PostgresQueue(container.pool).add(job)

    for _ in range(5):
        await drain(workers)
        await make_due(container)

    assert seen == [job] * runs
    assert await rows(container) == [("failed" if error else "succeeded", runs)]


async def test_a_job_added_in_a_rolled_back_transaction_does_not_exist(container):
    with pytest.raises(RuntimeError):
        async with container.pool.connection() as conn:
            await enqueue(conn, a_job())
            raise RuntimeError("the save failed")

    assert await rows(container) == []


async def test_a_dead_workers_job_runs_again_until_its_attempts_are_used_up(container):
    workers = Workers(container.pool, {})
    await workers.app.open_async(container.pool)
    await PostgresQueue(container.pool).add(a_job())

    for expected in [("todo", 1), ("todo", 2), ("failed", 3)]:
        async with container.pool.connection() as conn:  # taken by a worker that is no longer there
            await conn.execute("UPDATE procrastinate_jobs SET status = 'doing', scheduled_at = NULL")
        await workers.retry_stalled()
        assert await rows(container) == [expected]


async def test_an_upload_is_ingested_and_queues_its_graph_job(container, tenant, corpus_dir):
    container.config.graph.enabled = True
    path = corpus_dir / "public" / "employee-handbook.md"
    job = await container.enqueue_ingest(
        tenant, path.name, path.suffix, path.read_bytes(), [], [], everyone=True
    )
    workers = Workers(container.pool, {"ingest": (container.ingest_job, 1)})
    await workers.app.open_async(container.pool)

    await drain(workers)

    assert await rows(container) == [("succeeded", 1)]
    assert await rows(container, "graph") == [("todo", 0)]
    await container.ingest_job(job)  # a second run replaces the document instead of copying it
    assert await container.chunks.count(tenant) == 4


async def test_started_workers_run_a_job_and_stop(container):
    ran = asyncio.Event()

    async def handler(job: Job) -> None:
        ran.set()

    workers = Workers(container.pool, {"ingest": (handler, 2)})
    await workers.start()
    try:
        await PostgresQueue(container.pool).add(a_job())
        await asyncio.wait_for(ran.wait(), 10)
    finally:
        await asyncio.wait_for(workers.stop(), 20)
