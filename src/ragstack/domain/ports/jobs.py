from __future__ import annotations

from typing import Protocol, runtime_checkable

from ragstack.domain.models import Job


@runtime_checkable
class JobQueue(Protocol):
    async def add(self, job: Job) -> None: ...
