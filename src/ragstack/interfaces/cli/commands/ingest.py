from __future__ import annotations

import time
from pathlib import Path

import typer

from ragstack.application.evaluation.index_stats import add_index_stats
from ragstack.infrastructure.config.settings import Settings

from ._common import run


def ingest(
    files: list[Path] = typer.Argument(..., exists=True),
    tenant: str = typer.Option("default"),
    user: list[str] = typer.Option([], help="grant to these user ids"),
    group: list[str] = typer.Option([], help="grant to these group ids"),
    everyone: bool = typer.Option(False, help="grant to the whole tenant"),
    config: str | None = typer.Option(None, help="RetrievalConfig YAML (chunking section is used)"),
    index_stats: Path | None = typer.Option(
        None, help="JSON to add this run's index tokens and seconds to; defaults to RAGSTACK_INDEX_STATS"
    ),
    verbose: bool = typer.Option(False, "-v"),
) -> None:
    """Ingest FILES with the given access grants (deny by default: pass at least one)."""

    settings = Settings()
    stats = index_stats or (Path(settings.index_stats_path) if settings.index_stats_path else None)

    async def go(c):  # type: ignore[no-untyped-def]
        started = time.monotonic()
        for path in files:
            doc, n = await c.ingest_document(path, tenant, users=user, groups=group, everyone=everyone)
            typer.echo(f"✓ {path.name}: document {doc.id} ({n} chunks)")
        if stats is None:
            return
        graph = c.ingestion.graph
        openie = graph.openie if graph is not None else None
        add_index_stats(
            stats,
            {
                "index_seconds": time.monotonic() - started,
                "index_tokens_in": float(openie.tokens_in if openie is not None else 0),
                "index_tokens_out": float(openie.tokens_out if openie is not None else 0),
            },
        )

    run(go, config, verbose)
