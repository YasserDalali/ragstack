from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ragstack.application.config import RetrievalConfig
from ragstack.application.evaluation.index_stats import add_index_stats
from ragstack.infrastructure.config.logging import configure_logging
from ragstack.infrastructure.config.settings import Settings
from ragstack.infrastructure.di.container import Container, build_container, load_config


@contextmanager
def index_costs(c: Container, path: Path | None) -> Iterator[None]:
    """Adds the time and the LLM tokens of the indexing done inside to the stats file, also when it stops."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if path is not None:
            add_index_stats(path, c.index_llm, time.perf_counter() - t0)


def run[T](
    fn: Callable[[Container], Awaitable[T]],
    config: str | None = None,
    verbose: bool = False,
    check_model: bool = True,
) -> T:
    settings = Settings()
    configure_logging("DEBUG" if verbose else settings.log_level)
    cfg: RetrievalConfig = load_config(config or settings.config_path)

    async def _go() -> T:
        c = build_container(settings, cfg)
        await c.start(check_model=check_model)
        try:
            return await fn(c)
        finally:
            await c.stop()

    return asyncio.run(_go())
