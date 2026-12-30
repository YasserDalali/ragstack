"""Switch the embedding model: configure the new one, `reembed`, `activate`, restart the API, `drop` the old.

These commands run with the NEW model configured (RAGSTACK_FASTEMBED_MODEL and friends), so they start
without the check that the configured model is the active one. `reembed` also runs with the ACTIVE model
configured, to fill in vectors it lacks."""

from __future__ import annotations

import typer

from ragstack.infrastructure.db.models import activate as activate_model
from ragstack.infrastructure.db.models import drop_model, embedded_chunks, model_id_by_name, register_model
from ragstack.infrastructure.db.models import reembed as reembed_model
from ragstack.infrastructure.repositories.graph import PostgresGraph

from ._common import run

app = typer.Typer(help="Switch the embedding model without downtime.", no_args_is_help=True)


@app.command("list")
def list_models() -> None:
    """Show every registered model, its status and how many of the chunks it has embedded."""

    async def go(c):  # type: ignore[no-untyped-def]
        async with c.pool.connection() as conn:
            cur = await conn.execute("SELECT id, name, dimension, status FROM embedding_models ORDER BY id")
            registered = await cur.fetchall()
        for model_id, name, dimension, status in registered:
            vectors, chunks = await embedded_chunks(c.pool, model_id)
            typer.echo(f"{model_id}  {status:<9} {name} ({dimension} dims)  {vectors}/{chunks} vectors")

    run(go, check_model=False)


@app.command()
def reembed(batch_size: int = typer.Option(64), verbose: bool = typer.Option(False, "-v")) -> None:
    """Embed every chunk the CONFIGURED model has no vector for into its own table. Safe to re-run; search
    keeps using the active model until `activate`. With the active model configured, it fills its gaps."""

    async def go(c):  # type: ignore[no-untyped-def]
        model_id = await register_model(c.pool, c.embedder.name, c.embedder.dimension)
        n = await reembed_model(c.pool, c.embedder, model_id, batch_size)
        graph = PostgresGraph(c.pool, model_id, c.config.graph.synonym_threshold, c.config.graph.synonym_k)
        n_graph = await graph.reembed(c.embedder, batch_size)
        async with c.pool.connection() as conn:
            cur = await conn.execute("SELECT status FROM embedding_models WHERE id = %s", (model_id,))
            (status,) = await cur.fetchone()
        then = "Search uses it already." if status == "active" else "Next: ragstack models activate"
        graph_note = f" and {n_graph} graph entries" if n_graph else ""
        typer.echo(f"✓ {c.embedder.name}: embedded {n} chunks{graph_note} (model {model_id}). {then}")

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
