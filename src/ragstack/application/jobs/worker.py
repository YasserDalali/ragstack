from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from ragstack.domain.models import Job, Lane
from ragstack.domain.ports import Handler, JobQueue

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 10.0
QUEUE_RETRY_SECONDS = 1.0


@asynccontextmanager
async def heartbeat(queue: JobQueue, job: Job) -> AsyncIterator[None]:
    stop = asyncio.Event()

    async def beat() -> None:
        while True:
            try:
                await asyncio.wait_for(stop.wait(), HEARTBEAT_SECONDS)
                return
            except TimeoutError:
                try:
                    await queue.heartbeat(job)
                except Exception:  # one missed beat must not end the ones after it
                    log.warning("heartbeat for job %s failed", job.id, exc_info=True)

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        stop.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def work(queue: JobQueue, lane: Lane, handler: Handler) -> None:
    while True:
        try:
            await _run(queue, lane, await queue.take(lane), handler)
        except Exception:  # the queue itself failed; a job left running is reclaimed by its heartbeat
            log.exception("%s worker could not reach the queue", lane)
            await asyncio.sleep(QUEUE_RETRY_SECONDS)


async def _run(queue: JobQueue, lane: Lane, job: Job, handler: Handler) -> None:
    try:
        async with heartbeat(queue, job):
            await handler(job)
    except Exception as error:
        log.warning("job %s (%s) failed: %s: %s", job.id, lane, type(error).__name__, error)
        await queue.fail(job, error)
    else:
        await queue.done(job)
