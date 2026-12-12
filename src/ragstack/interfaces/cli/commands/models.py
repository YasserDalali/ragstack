"""Switch the embedding model: configure the new one, `reembed`, `activate`, restart the API, `drop` the old.

These commands run with the NEW model configured (RAGSTACK_FASTEMBED_MODEL and friends), so they start
without the check that the configured model is the active one."""

from __future__ import annotations

import typer

from ragstack.infrastructure.db.models import activate as activate_model
from ragstack.infrastructure.db.models import drop_model, model_id_by_name, register_model
from ragstack.infrastructure.db.models import reembed as reembed_model

from ._common import run

app = typer.Typer(help="Switch the embedding model without downtime.", no_args_is_help=True)


@app.command("list")
def list_models() -> None:
    """Show every registered model and its status."""

    async def go(c):  # type: ignore[no-untyped-def]
        async with c.pool.connection() as conn:
            cur = await conn.execute("SELECT id, name, dimension, status FROM embedding_models ORDER BY id")
            for model_id, name, dimension, status in await cur.fetchall():
                typer.echo(f"{model_id}  {status:<9} {name} ({dimension} dims)")

    run(go, check_model=False)


@app.command()
def reembed(batch_size: int = typer.Option(64), verbose: bool = typer.Option(False, "-v")) -> None:
    """Embed every chunk with the CONFIGURED model into its own table. Safe to re-run; search keeps using
    the active model until `activate`."""

    async def go(c):  # type: ignore[no-untyped-def]
        model_id = await register_model(c.pool, c.embedder.name, c.embedder.dimension)
        n = await reembed_model(c.pool, c.embedder, model_id, batch_size)
        typer.echo(
            f"✓ {c.embedder.name}: embedded {n} chunks (model {model_id}). Next: ragstack models activate"
        )

    run(go, verbose=verbose, check_model=False)


@app.command()
def activate() -> None:
    """Make the CONFIGURED model active. Fails if a chunk still lacks a vector. Restart the API after."""

    async def go(c):  # type: ignore[no-untyped-def]
        await activate_model(c.pool, await model_id_by_name(c.pool, c.embedder.name))
        typer.echo(f"✓ {c.embedder.name} is active. Restart the API. The old model is kept for a rollback.")

    run(go, check_model=False)


@app.command()
def drop(name: str) -> None:
    """Delete a retired model's vectors (ends the rollback option). The active model is refused."""

    async def go(c):  # type: ignore[no-untyped-def]
        await drop_model(c.pool, await model_id_by_name(c.pool, name))
        typer.echo(f"✓ dropped {name}")

    run(go, check_model=False)
