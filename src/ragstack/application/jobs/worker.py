from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from ragstack.domain.models import Job, Lane
from ragstack.domain.ports import Handler, JobQueue

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 10.0


@asynccontextmanager
async def heartbeat(queue: JobQueue, job: Job) -> AsyncIterator[None]:
    stop = asyncio.Event()

    async def beat() -> None:
        while True:
            try:
                await asyncio.wait_for(stop.wait(), HEARTBEAT_SECONDS)
                return
            except TimeoutError:
                await queue.heartbeat(job)

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        stop.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def work(queue: JobQueue, lane: Lane, handler: Handler) -> None:
    while True:
        job = await queue.take(lane)
        try:
            async with heartbeat(queue, job):
                await handler(job)
            await queue.done(job)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.warning("job %s (%s) failed: %s: %s", job.id, lane, type(error).__name__, error)
            await queue.fail(job, error)
