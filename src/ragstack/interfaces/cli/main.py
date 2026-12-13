from __future__ import annotations

import typer

from .commands import access, ask, evaluate, ingest, models, serve, users

app = typer.Typer(help="ragstack: permission-aware hybrid RAG with evals.", no_args_is_help=True)
app.command()(ingest.ingest)
app.command()(ask.ask)
app.command()(ask.search)
app.command("eval")(evaluate.evaluate)
app.command()(users.user)
app.command()(serve.serve)
app.command()(serve.migrate)
app.add_typer(models.app, name="models")
app.add_typer(access.app, name="access")

if __name__ == "__main__":
    app()
