"""The job queue and its workers, on Procrastinate. Its tables are in our database, so a job can be added in
the same transaction as a document. Success is recorded afterwards, so a job must be safe to run twice."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from procrastinate import App, BaseRetryStrategy, PsycopgConnector, RetryStrategy
from procrastinate.jobs import Job as QueuedJob
from procrastinate.jobs import Status
from procrastinate.manager import JobManager
from procrastinate.retry import RetryDecision
from procrastinate.tasks import configure_task
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from ragstack.domain.exceptions import PermanentJobError
from ragstack.domain.models import Job, Lane

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
STALLED_SECONDS = 60
SHUTDOWN_SECONDS = 10
RESTART_SECONDS = 1.0

Handler = Callable[[Job], Awaitable[None]]


class _Retry(RetryStrategy):
    def get_retry_decision(self, *, exception: BaseException, job: QueuedJob) -> RetryDecision | None:
        if isinstance(exception, PermanentJobError):
            return None
        return super().get_retry_decision(exception=exception, job=job)


# `job.attempts` counts the runs before this one, and the wait is 2s, then 4s
RETRY: BaseRetryStrategy = _Retry(max_attempts=MAX_ATTEMPTS - 1, exponential_wait=2)

# only ever runs on a connection the caller passes in, so it is never opened
_on_caller_connection = JobManager(PsycopgConnector())


async def enqueue(conn: AsyncConnection[Any], job: Job) -> None:
    """Adds the job inside the connection's transaction."""
    deferrer = configure_task(
        name=job.lane, job_manager=_on_caller_connection, queue=job.lane, connection=conn
    )
    await deferrer.defer_async(**job.model_dump(mode="json"))


class PostgresQueue:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def add(self, job: Job) -> None:
        async with self.pool.connection() as conn:
            await enqueue(conn, job)


class Workers:
    def __init__(self, pool: AsyncConnectionPool, lanes: dict[Lane, tuple[Handler, int]]) -> None:
        self.pool = pool
        self.app = App(connector=PsycopgConnector())
        self.concurrency: dict[str, int] = {"maintenance": 1}
        for lane, (handler, count) in lanes.items():
            self._register(lane, handler)
            self.concurrency[lane] = count
        task = self.app.task(name="retry_stalled", queue="maintenance")(self.retry_stalled)
        self.app.periodic(cron="* * * * *")(task)
        self._tasks: list[asyncio.Task[None]] = []
        self._stopping = False

    def _register(self, lane: Lane, handler: Handler) -> None:
        async def run(**payload: Any) -> None:
            await handler(Job.model_validate(payload))

        self.app.task(name=lane, queue=lane, retry=RETRY)(run)

    async def retry_stalled(self, timestamp: int = 0, seconds: float = STALLED_SECONDS) -> None:
        """Procrastinate finds the jobs of a dead worker but leaves it to us to run them again."""
        jobs = self.app.job_manager
        for job in await jobs.get_stalled_jobs(seconds_since_heartbeat=seconds):
            if job.attempts < MAX_ATTEMPTS - 1:
                await jobs.retry_job(job)
            else:  # it took its worker down every time
                await jobs.finish_job(job, Status.FAILED, delete_job=False)

    async def start(self) -> None:
        await self.app.open_async(self.pool)
        self._stopping = False
        self._tasks = [asyncio.create_task(self._work(q, n)) for q, n in self.concurrency.items()]

    async def _work(self, queue: str, concurrency: int) -> None:
        """A Procrastinate worker stops on a database error, so start it again."""
        while not self._stopping:
            try:
                await self.app.run_worker_async(
                    queues=[queue],
                    concurrency=concurrency,
                    install_signal_handlers=False,
                    shutdown_graceful_timeout=SHUTDOWN_SECONDS,
                    stalled_worker_timeout=STALLED_SECONDS,
                )
            except Exception:
                log.exception("%s worker stopped, starting it again", queue)
            if not self._stopping:
                await asyncio.sleep(RESTART_SECONDS)

    async def stop(self) -> None:
        self._stopping = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
