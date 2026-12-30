from __future__ import annotations

import json
from pathlib import Path

import typer

from ragstack.application.evaluation import comparison_table, load_golden
from ragstack.application.evaluation.index_stats import load_index_stats
from ragstack.infrastructure.di.container import load_config

from ._common import run


def evaluate(
    golden: Path = typer.Argument(..., exists=True, help="JSONL golden set"),
    config: list[Path] = typer.Option(
        [], "--config", help="one or more RetrievalConfig YAMLs; default config when none"
    ),
    tag: list[str] = typer.Option([], "--tag", help="run only the cases that carry every given tag"),
    out: Path = typer.Option(Path("evals/runs"), help="where to write results"),
    fail_on_leak: bool = typer.Option(True, help="exit 1 when any config leaks a forbidden document"),
    index_stats: Path | None = typer.Option(
        None,
        exists=True,
        help="JSON with index_cost_usd, index_seconds, index_tokens_in, index_tokens_out; "
        "applies to every config in this run, so run once per index",
    ),
) -> None:
    """Run every config over the golden set, print the comparison table, write JSON results."""
    cases = [c for c in load_golden(golden) if set(tag) <= set(c.tags)]
    if not cases:
        raise typer.BadParameter(f"no case in {golden} carries the tag(s) {tag}")
    configs = [load_config(p) for p in config] or [load_config(None)]
    stats = load_index_stats(index_stats) if index_stats else None

    async def go(c):  # type: ignore[no-untyped-def]
        runs = []
        for cfg in configs:
            sub = c.with_config(cfg)
            if cfg.graph.enabled:  # without its graph a chunk is found by dense search only: not the method
                for tenant in sorted({case.tenant_id for case in cases}):
                    pending = await sub.graph_store.count_pending(tenant)
                    if pending:
                        typer.echo(
                            f"{cfg.name} needs a graph, and {pending} chunks of {tenant} have none. "
                            f"Run: ragstack graph build --tenant {tenant}",
                            err=True,
                        )
                        if pending > 0.01 * await sub.chunks.count(tenant):  # a few that never parse are fine
                            raise typer.Exit(code=1)
            run_ = await sub.eval_runner().run(cfg.name, cfg.model_dump(), cases, stats)
            runs.append(run_)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{run_.id}-{cfg.name}.json").write_text(run_.model_dump_json(indent=2))
            typer.secho(
                f"✓ {cfg.name}: {json.dumps({k: round(v, 3) for k, v in run_.metrics.items()})}",
                fg="green",
            )
        table = comparison_table(runs)
        typer.echo("\n" + table)
        (out / "latest.md").write_text(table)
        leaked = [r.name for r in runs if r.metrics.get("leak_rate", 0) > 0]
        if fail_on_leak and leaked:
            typer.secho(f"LEAK in {leaked}", fg="red", err=True)
            raise typer.Exit(code=1)

    run(go)
