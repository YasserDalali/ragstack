"""Job rows and the Postgres queue. Both lanes share one table shape, so one set of statements serves them."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

from psycopg import AsyncCursor
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from ragstack.domain.exceptions import JobLost, PermanentJobError
from ragstack.domain.models import AccessGrant, Job, Lane, PrincipalType

TABLES: dict[Lane, str] = {"ingest": "ingest_jobs", "graph": "graph_jobs"}
MAX_ATTEMPTS = 3
MAX_RETRY_SECONDS = 60
HEARTBEAT_TIMEOUT_SECONDS = 60
POLL_SECONDS = 0.5

_INSERT = (
    "INSERT INTO {table} (id, tenant_id, document_id, source_name, path, grants) VALUES (%s,%s,%s,%s,%s,%s)"
)

_TAKE = """
WITH candidate AS (
    SELECT id FROM {table}
    WHERE status = 'queued' AND run_after <= now()
    ORDER BY created_at
    LIMIT 1
    FOR UPDATE SKIP LOCKED
)
UPDATE {table} j
SET status = 'running', worker_id = %(worker)s, attempts = j.attempts + 1,
    last_heartbeat = now(), updated_at = now()
FROM candidate
WHERE j.id = candidate.id
RETURNING j.*
"""

_RECLAIM = """
UPDATE {table}
SET status = CASE WHEN attempts >= %(max_attempts)s THEN 'dead' ELSE 'queued' END,
    run_after = now() + make_interval(secs => LEAST(power(2, attempts), %(retry_cap)s)),
    worker_id = NULL, error = 'heartbeat lost', updated_at = now()
WHERE status = 'running' AND last_heartbeat < now() - make_interval(secs => %(timeout)s)
"""

# a claim is one worker on one attempt: all tasks of a process share a worker id
_OWNED = "id = %(id)s AND status = 'running' AND worker_id = %(worker)s AND attempts = %(attempts)s"

_FAIL = """
UPDATE {table}
SET status = CASE WHEN %(permanent)s OR attempts >= %(max_attempts)s THEN 'dead' ELSE 'queued' END,
    run_after = now() + make_interval(secs => LEAST(power(2, attempts), %(retry_cap)s)),
    worker_id = NULL, error = %(error)s, updated_at = now()
WHERE {owned}
"""

_DONE = """
UPDATE {table} SET status = 'succeeded', worker_id = NULL, updated_at = now() WHERE {owned}
"""

_HEARTBEAT = """
UPDATE {table} SET last_heartbeat = now() WHERE {owned}
"""


def _grants(grants: list[AccessGrant]) -> str:
    return json.dumps(
        [{"principal_type": g.principal_type.value, "principal_id": g.principal_id} for g in grants]
    )


async def finish(cur: AsyncCursor[Any], job: Job) -> None:
    """Marks a job succeeded inside the caller's transaction, so its work and its state land together."""
    await cur.execute(_DONE.format(table=TABLES[job.lane], owned=_OWNED), _claim(job))
    if cur.rowcount != 1:
        raise JobLost(f"{job.id}: another claim took this job over, so its work is rolled back")


def _claim(job: Job) -> dict[str, Any]:
    return {"id": job.id, "worker": job.worker_id, "attempts": job.attempts}


async def enqueue(cur: AsyncCursor[Any], job: Job) -> None:
    """Adds a job row inside the caller's transaction, so an ingest and its graph job land together."""
    await cur.execute(
        _INSERT.format(table=TABLES[job.lane]),
        (
            job.id,
            job.tenant_id,
            job.document_id,
            job.source_name,
            job.path,
            _grants(job.grants),
        ),
    )


def _job(lane: Lane, row: dict[str, Any]) -> Job:
    return Job(
        id=row["id"],
        lane=lane,
        tenant_id=row["tenant_id"],
        document_id=row["document_id"],
        source_name=row["source_name"],
        path=row["path"],
        grants=[
            AccessGrant(
                document_id=row["document_id"],
                principal_type=PrincipalType(g["principal_type"]),
                principal_id=g["principal_id"],
            )
            for g in row["grants"] or []
        ],
        attempts=row["attempts"],
        worker_id=row["worker_id"],
        created_at=row["created_at"],
    )


class PostgresQueue:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        worker_id: str | None = None,
        max_attempts: int = MAX_ATTEMPTS,
        retry_cap: int = MAX_RETRY_SECONDS,
        heartbeat_timeout: int = HEARTBEAT_TIMEOUT_SECONDS,
        poll: float = POLL_SECONDS,
    ) -> None:
        self.pool = pool
        self.worker_id = worker_id or uuid4().hex
        self.max_attempts = max_attempts
        self.retry_cap = retry_cap
        self.heartbeat_timeout = heartbeat_timeout
        self.poll = poll

    async def add(self, job: Job) -> None:
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await enqueue(cur, job)

    async def take(self, lane: Lane) -> Job:
        table = TABLES[lane]
        limits = {
            "worker": self.worker_id,
            "max_attempts": self.max_attempts,
            "retry_cap": self.retry_cap,
            "timeout": self.heartbeat_timeout,
        }
        while True:
            async with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(_RECLAIM.format(table=table), limits)
                await cur.execute(_TAKE.format(table=table), limits)
                row = await cur.fetchone()
            if row is not None:
                return _job(lane, row)
            await asyncio.sleep(self.poll)

    async def heartbeat(self, job: Job) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(_HEARTBEAT.format(table=TABLES[job.lane], owned=_OWNED), _claim(job))

    async def done(self, job: Job) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(_DONE.format(table=TABLES[job.lane], owned=_OWNED), _claim(job))

    async def fail(self, job: Job, error: BaseException) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                _FAIL.format(table=TABLES[job.lane], owned=_OWNED),
                {
                    **_claim(job),
                    "error": f"{type(error).__name__}: {error}"[:1000],
                    "permanent": isinstance(error, PermanentJobError),
                    "max_attempts": self.max_attempts,
                    "retry_cap": self.retry_cap,
                },
            )
