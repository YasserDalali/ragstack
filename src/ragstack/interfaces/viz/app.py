"""The retrieval lab. A launcher page, then a graph (HippoRAG 2) or hybrid (dense + BM25) view of one
project. Long jobs stream each step as a server-sent event while they run."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from psycopg.rows import dict_row
from pydantic import BaseModel

from ragstack.domain.services.graph import graph_edges
from ragstack.infrastructure.di.container import Container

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


_LOCAL = {"127.0.0.1", "::1", "localhost", "testclient"}
_MAX_NODES = 400
_SAMPLE = Path("evals/graph-sample")


def create_app(container: Container, sample_root: Path = _SAMPLE) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await container.start()
        try:
            yield
        finally:
            await container.stop()

    app = FastAPI(title="ragstack HippoRAG 2 live view", lifespan=lifespan)

    def page() -> Response:
        index = _WEB / "index.html"
        if not index.is_file():
            return HTMLResponse(_MISSING, status_code=503, headers={"Cache-Control": "no-store"})
        return FileResponse(index, headers={"Cache-Control": "no-store"})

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

    @app.get("/api/users")
    async def users(tenant: str) -> list[dict[str, Any]]:
        sql = (
            "SELECT u.id, coalesce(array_agg(g.group_id) FILTER (WHERE g.group_id IS NOT NULL), '{}') "
            "AS groups "
            "FROM users u LEFT JOIN group_members g ON g.tenant_id = u.tenant_id AND g.user_id = u.id "
            "WHERE u.tenant_id = %s GROUP BY u.id ORDER BY u.id"
        )
        assert container.pool is not None
        async with container.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, (tenant,))
            return list(await cur.fetchall())

    @app.get("/api/graph")
    async def graph(tenant: str, user: str) -> dict[str, Any]:
        principal = await container.access.resolve(tenant, user)
        sub = await container.graph_store.subgraph(principal)
        edges = graph_edges(sub)
        degree: dict[str, int] = {}
        for a, b, _ in edges:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
        chunk_ids = {c for c, _ in sub.mentions}
        keep = set(sorted(degree, key=lambda n: degree[n], reverse=True)[:_MAX_NODES])
        edges = [e for e in edges if e[0] in keep and e[1] in keep]
        kinds = {(min(a, b), max(a, b)): "fact" for a, b, _ in sub.fact_edges}
        kinds.update({(min(a, b), max(a, b)): "synonym" for a, b, _ in sub.synonym_edges})
        phrase_ids = [n for n in keep if n not in chunk_ids]
        texts = await container.graph_store.phrase_texts(principal, phrase_ids)
        chunks = {
            c.id: (c, src) for c, src in await container.graph_store.chunks(principal, list(keep & chunk_ids))
        }
        nodes = [{"id": p, "kind": "phrase", "label": texts.get(p, p[:6])} for p in phrase_ids]
        nodes += [
            {"id": cid, "kind": "chunk", "label": src, "text": c.text[:300]}
            for cid, (c, src) in chunks.items()
        ]
        return {
            "nodes": nodes,
            "edges": [
                {"a": a, "b": b, "w": w, "kind": kinds.get((min(a, b), max(a, b)), "mention")}
                for a, b, w in edges
            ],
            "truncated": len(degree) > _MAX_NODES,
        }

    projects = Projects(container, sample_root)
    llm = LlmChoice(container)

    def local_only(request: Request) -> None:
        if request.client is None or request.client.host not in _LOCAL:
            raise HTTPException(403, "settings can only be changed from this machine")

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
    async def add_project(body: NewProject, request: Request) -> dict[str, str]:
        local_only(request)
        try:
            return {"id": await projects.add(body.source, body.method, body.title, body.folder, body.dataset)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.delete("/api/projects/{project}")
    async def delete_project(project: str, request: Request) -> dict[str, bool]:
        local_only(request)
        try:
            await projects.delete(project)
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
        return {"ok": True}

    @app.get("/api/doc")
    async def doc_readers(name: str, project: str | None = None) -> dict[str, Any]:
        try:
            return await projects.readers(project or projects.default, name)
        except KeyError as e:
            raise HTTPException(404, "unknown document") from e

    @app.delete("/api/doc")
    async def delete_doc(name: str, request: Request, project: str | None = None) -> dict[str, bool]:
        local_only(request)
        try:
            return {"ok": await projects.delete_document(project or projects.default, name)}
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return llm.status()

    @app.post("/api/settings")
    async def set_settings(body: LlmBody, request: Request) -> dict[str, Any]:
        local_only(request)
        try:
            llm.apply(body.provider, body.model, body.api_key)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return llm.status()

    @app.post("/api/settings/test")
    async def test_settings(request: Request) -> dict[str, Any]:
        local_only(request)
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
        return await (await projects.lab(project)).reset()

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
