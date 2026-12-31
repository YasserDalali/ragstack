import asyncio

import pytest

from ragstack.application.jobs import work
from ragstack.domain.exceptions import PermanentJobError
from ragstack.domain.models import Job


class FakeQueue:
    def __init__(self, jobs: list[Job]) -> None:
        self.jobs = list(jobs)
        self.done_ids: list[str] = []
        self.failed: list[tuple[str, BaseException]] = []
        self.beats = 0

    async def take(self, lane: str) -> Job:
        if not self.jobs:
            raise asyncio.CancelledError
        return self.jobs.pop(0)

    async def heartbeat(self, job: Job) -> None:
        self.beats += 1

    async def done(self, job: Job) -> None:
        self.done_ids.append(job.id)

    async def fail(self, job: Job, error: BaseException) -> None:
        self.failed.append((job.id, error))


def a_job(job_id: str = "j1") -> Job:
    return Job(id=job_id, lane="ingest", tenant_id="t", document_id="d")


async def test_a_job_that_works_is_marked_done():
    queue = FakeQueue([a_job()])
    seen: list[str] = []

    async def handler(job: Job) -> None:
        seen.append(job.id)

    with pytest.raises(asyncio.CancelledError):
        await work(queue, "ingest", handler)
    assert seen == ["j1"]
    assert queue.done_ids == ["j1"]
    assert queue.failed == []


async def test_a_failing_job_is_handed_to_the_queue_and_the_loop_goes_on():
    queue = FakeQueue([a_job("bad"), a_job("good")])
    done: list[str] = []

    async def handler(job: Job) -> None:
        if job.id == "bad":
            raise RuntimeError("boom")
        done.append(job.id)

    with pytest.raises(asyncio.CancelledError):
        await work(queue, "ingest", handler)
    assert [job_id for job_id, _ in queue.failed] == ["bad"]
    assert isinstance(queue.failed[0][1], RuntimeError)
    assert done == ["good"] and queue.done_ids == ["good"]


async def test_a_permanent_error_reaches_the_queue_as_it_is():
    queue = FakeQueue([a_job()])

    async def handler(job: Job) -> None:
        raise PermanentJobError("broken file")

    with pytest.raises(asyncio.CancelledError):
        await work(queue, "ingest", handler)
    assert isinstance(queue.failed[0][1], PermanentJobError)


async def test_heartbeats_run_while_the_handler_works(monkeypatch):
    monkeypatch.setattr("ragstack.application.jobs.worker.HEARTBEAT_SECONDS", 0.01)
    queue = FakeQueue([a_job()])

    async def handler(job: Job) -> None:
        await asyncio.sleep(0.05)

    with pytest.raises(asyncio.CancelledError):
        await work(queue, "ingest", handler)
    assert queue.beats >= 2


@pytest.mark.parametrize("broken", ["take", "done", "fail"])
async def test_a_queue_error_does_not_stop_the_worker(monkeypatch, broken):
    monkeypatch.setattr("ragstack.application.jobs.worker.QUEUE_RETRY_SECONDS", 0)

    class Flaky(FakeQueue):
        broke = False

        def maybe_break(self, call: str) -> None:
            if call == broken and not self.broke:
                self.broke = True
                raise ConnectionError("database is gone")

        async def take(self, lane: str) -> Job:
            self.maybe_break("take")
            return await super().take(lane)

        async def done(self, job: Job) -> None:
            self.maybe_break("done")
            await super().done(job)

        async def fail(self, job: Job, error: BaseException) -> None:
            self.maybe_break("fail")
            await super().fail(job, error)

    queue = Flaky([a_job("first"), a_job("second")])

    async def handler(job: Job) -> None:
        if broken == "fail" and job.id == "first":
            raise RuntimeError("boom")

    with pytest.raises(asyncio.CancelledError):
        await work(queue, "ingest", handler)
    assert queue.broke
    assert "second" in queue.done_ids
    if broken == "done":
        assert queue.failed == []  # the work succeeded, so it is not recorded as a failure


async def test_one_failed_heartbeat_does_not_stop_the_next_ones(monkeypatch):
    monkeypatch.setattr("ragstack.application.jobs.worker.HEARTBEAT_SECONDS", 0.01)

    class Flaky(FakeQueue):
        async def heartbeat(self, job: Job) -> None:
            await super().heartbeat(job)
            if self.beats == 1:
                raise ConnectionError("database is gone")

    queue = Flaky([a_job()])

    async def handler(job: Job) -> None:
        await asyncio.sleep(0.05)

    with pytest.raises(asyncio.CancelledError):
        await work(queue, "ingest", handler)
    assert queue.beats >= 2
