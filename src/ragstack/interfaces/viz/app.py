"""The retrieval lab. A launcher page, then a graph (HippoRAG 2) or hybrid (dense + BM25) view of one
project. Long jobs stream each step as a server-sent event while they run."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from ragstack.infrastructure.di.container import Container

from .guard import LocalOnly
from .lab import Busy
from .llm_choice import LlmChoice
from .projects import Projects

_HERE = Path(__file__).parent
_WEB = _HERE / "web"  # the built React app (`make web`); one index.html serves every page path
_PAGES = ("", "graph", "hybrid")
_MISSING = """<!doctype html><meta charset=utf-8><title>RagStack</title>
<body style="font:15px system-ui;max-width:560px;margin:15vh auto">
<h2>The web app is not built yet</h2>
<p>Run <code>make web</code>, then reload. For live editing, run <code>npm run dev</code> in
<code>frontend/</code> and open the address it prints.</p>"""


class NewProject(BaseModel):
    source: str = "folder"
    method: str = "hybrid"
    folder: str = ""
    dataset: str = ""
    title: str = ""


class LlmBody(BaseModel):
    provider: str
    model: str
    api_key: str | None = None


_SAMPLE = Path("evals/graph-sample")


def create_app(container: Container, sample_root: Path = _SAMPLE) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await container.start()
        try:
            yield
        finally:
            await container.stop()

    app = FastAPI(title="ragstack retrieval lab", lifespan=lifespan)
    app.add_middleware(LocalOnly)

    def page() -> Response:
        index = _WEB / "index.html"
        if not index.is_file():
            return HTMLResponse(_MISSING, status_code=503, headers={"Cache-Control": "no-store"})
        # no other site may show the page inside its own, where a click could land on Reset
        headers = {"Cache-Control": "no-store", "Content-Security-Policy": "frame-ancestors 'none'"}
        return FileResponse(index, headers=headers)

    for route in _PAGES:
        app.add_api_route(f"/{route}", page, methods=["GET"], include_in_schema=False)

    @app.get("/static/{path:path}")
    async def asset(path: str) -> FileResponse:
        file = (_WEB / path).resolve()
        if not file.is_file() or _WEB.resolve() not in file.parents:
            raise HTTPException(404)
        hashed = file.parent.name == "assets"  # build output with a content hash in its name never changes
        cache = "public, max-age=31536000, immutable" if hashed else "no-store"
        return FileResponse(file, headers={"Cache-Control": cache})

    projects = Projects(container, sample_root)
    llm = LlmChoice(container)

    def sse(events: AsyncIterator[tuple[str, dict[str, Any]]]) -> StreamingResponse:
        async def body() -> AsyncIterator[str]:
            async for step, payload in events:
                yield f"event: {step}\ndata: {json.dumps(payload, default=str)}\n\n"

        return StreamingResponse(
            body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    # ---- projects and settings ---------------------------------------------------------------
    @app.get("/api/datasets")
    async def datasets() -> list[dict[str, Any]]:
        return projects.datasets()

    @app.get("/api/projects")
    async def list_projects() -> list[dict[str, Any]]:
        return await projects.listing()

    @app.post("/api/projects")
    async def add_project(body: NewProject) -> dict[str, str]:
        try:
            return {"id": await projects.add(body.source, body.method, body.title, body.folder, body.dataset)}
        except (ValueError, OSError, KeyError) as e:  # what a folder or its manifest can get wrong
            raise HTTPException(400, f"{type(e).__name__}: {e}" if isinstance(e, KeyError) else str(e)) from e

    @app.delete("/api/projects/{project}")
    async def delete_project(project: str) -> dict[str, bool]:
        try:
            await projects.delete(project)
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
        except Busy as e:
            raise HTTPException(409, str(e)) from e
        return {"ok": True}

    @app.get("/api/doc")
    async def doc_readers(name: str, project: str | None = None) -> dict[str, Any]:
        try:
            return await projects.readers(project or projects.default, name)
        except KeyError as e:
            raise HTTPException(404, "unknown document") from e

    @app.delete("/api/doc")
    async def delete_doc(name: str, project: str | None = None) -> dict[str, bool]:
        try:
            return {"ok": await projects.delete_document(project or projects.default, name)}
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return llm.status()

    @app.post("/api/settings")
    async def set_settings(body: LlmBody) -> dict[str, Any]:
        try:
            llm.apply(body.provider, body.model, body.api_key)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return llm.status()

    @app.post("/api/settings/test")
    async def test_settings() -> dict[str, Any]:
        return await llm.test()

    # ---- one project -------------------------------------------------------------------------
    @app.get("/api/sample")
    async def sample(project: str | None = None) -> dict[str, Any]:
        lab = await projects.lab(project)
        return {**lab.sample.public(), "state": await lab.state()}

    @app.get("/api/state")
    async def state(project: str | None = None) -> dict[str, Any]:
        return await (await projects.lab(project)).state()

    @app.post("/api/reset")
    async def reset(project: str | None = None) -> dict[str, Any]:
        try:
            return await projects.reset(project or projects.default)
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
        except Busy as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/index")
    async def index(
        project: str | None = None, groups: list[str] | None = Query(default=None), graph: bool = True
    ) -> StreamingResponse:
        return sse((await projects.lab(project)).index(set(groups) if groups else None, graph))

    @app.get("/api/ask")
    async def ask(
        user: str,
        q: str = Query(min_length=1),
        answer: bool = True,
        compare: bool = True,
        project: str | None = None,
    ) -> StreamingResponse:
        return sse((await projects.lab(project)).query(user, q, answer, compare))

    @app.get("/api/lab-graph")
    async def lab_graph(user: str, ghosts: bool = False, project: str | None = None) -> dict[str, Any]:
        return await (await projects.lab(project)).graph(user, ghosts)

    @app.get("/api/hybrid-map")
    async def hybrid_map(user: str, project: str | None = None) -> dict[str, Any]:
        return await (await projects.hybrid(project)).map(user)

    @app.get("/api/hybrid-ask")
    async def hybrid_ask(
        user: str,
        q: str = Query(min_length=1),
        answer: bool = True,
        compare: bool = True,
        project: str | None = None,
    ) -> StreamingResponse:
        return sse((await projects.hybrid(project)).query(user, q, answer, compare))

    return app
