from __future__ import annotations

import typer

from ._common import run


def serve(host: str = "0.0.0.0", port: int = 8080, reload: bool = False) -> None:
    """Run the HTTP API (requires `ragstack[api]`)."""
    import uvicorn

    uvicorn.run("ragstack.interfaces.api.app:create_app", host=host, port=port, reload=reload, factory=True)


def migrate() -> None:
    """Apply pending migrations and exit."""

    async def go(c):  # type: ignore[no-untyped-def]
        typer.echo("✓ schema up to date")

    run(go)


def viz(
    host: str = "127.0.0.1",
    port: int = 8090,
    config: str = typer.Option("evals/configs/graph/hipporag2.yaml", help="RetrievalConfig YAML"),
) -> None:
    """Live view of HippoRAG 2 on your Postgres: each user's visible graph and every retrieval step."""
    import uvicorn

    from ragstack.infrastructure.config.settings import Settings
    from ragstack.infrastructure.di.container import build_container, load_config
    from ragstack.interfaces.viz.app import create_app

    uvicorn.run(create_app(build_container(Settings(), load_config(config))), host=host, port=port)
