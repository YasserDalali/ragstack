"""The HippoRAG 2 graph of documents that are already stored."""

from __future__ import annotations

from pathlib import Path

import typer

from ._common import index_costs, run

app = typer.Typer(help="Build the knowledge graph that graph retrieval walks.", no_args_is_help=True)


@app.command()
def build(
    tenant: str = typer.Option("default"),
    config: str | None = typer.Option(None, help="RetrievalConfig YAML (its graph section is used)"),
    index_stats: Path | None = typer.Option(None, help="add this run's cost and time to a JSON file"),
    verbose: bool = typer.Option(False, "-v"),
) -> None:
    """Extract the graph of every chunk that has none (two LLM calls per chunk). Safe to re-run: it resumes
    a stopped run, and adds what an ingest without the graph, or with a failed one, left out."""

    async def go(c):  # type: ignore[no-untyped-def]
        with index_costs(c, index_stats):
            done, failed = await c.graph_indexer.build(tenant)
        typer.echo(f"✓ {tenant}: graph built for {done} chunks")
        if failed:
            typer.secho(
                f"{failed} chunks failed (see the log); run this again to retry them", fg="yellow", err=True
            )

    run(go, config, verbose)
