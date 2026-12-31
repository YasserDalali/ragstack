import asyncio

from ragstack.infrastructure.queue import Workers


async def test_a_worker_that_stops_on_an_error_is_started_again(monkeypatch):
    monkeypatch.setattr("ragstack.infrastructure.queue.RESTART_SECONDS", 0)
    workers = Workers(None, {})  # type: ignore[arg-type]
    runs = 0

    async def run_worker(**kwargs: object) -> None:
        nonlocal runs
        runs += 1
        if runs == 1:
            raise ConnectionError("database is gone")
        workers._stopping = True

    monkeypatch.setattr(workers.app, "run_worker_async", run_worker)

    await asyncio.wait_for(workers._work("ingest", 1), 5)

    assert runs == 2
