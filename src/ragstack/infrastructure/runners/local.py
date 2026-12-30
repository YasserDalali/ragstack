from __future__ import annotations

import asyncio

from ragstack.application.jobs import work
from ragstack.domain.models import Lane
from ragstack.domain.ports import Handler, JobQueue


class LocalRunner:
    def __init__(self, queue: JobQueue) -> None:
        self.queue = queue
        self.tasks: list[asyncio.Task[None]] = []

    def start(self, lane: Lane, handler: Handler, count: int = 1) -> None:
        self.tasks += [
            asyncio.create_task(work(self.queue, lane, handler), name=f"{lane}-worker-{i}")
            for i in range(count)
        ]

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()
