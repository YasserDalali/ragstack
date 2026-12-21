"""Live view of HippoRAG 2 on a real Postgres. GET /api/graph draws the graph one user can see;
GET /api/search streams each retrieval step as a server-sent event while it runs."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, StreamingResponse
from psycopg.rows import dict_row

from ragstack.domain.services.graph import graph_edges
from ragstack.infrastructure.di.container import Container

from .lab import Lab
from .sample import load_sample

_PAGE = Path(__file__).with_name("index.html")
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

    @app.get("/")
    async def page() -> FileResponse:
        return FileResponse(_PAGE, headers={"Cache-Control": "no-store"})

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

    lab = Lab(container, load_sample(sample_root))

    def sse(events: AsyncIterator[tuple[str, dict[str, Any]]]) -> StreamingResponse:
        async def body() -> AsyncIterator[str]:
            async for step, payload in events:
                yield f"event: {step}\ndata: {json.dumps(payload, default=str)}\n\n"

        return StreamingResponse(
            body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/api/sample")
    async def sample() -> dict[str, Any]:
        return {**lab.sample.public(), "state": await lab.state()}

    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        return await lab.state()

    @app.post("/api/reset")
    async def reset() -> dict[str, Any]:
        return await lab.reset()

    @app.get("/api/index")
    async def index(groups: list[str] | None = Query(default=None)) -> StreamingResponse:
        return sse(lab.index(set(groups) if groups else None))

    @app.get("/api/ask")
    async def ask(
        user: str, q: str = Query(min_length=1), answer: bool = True, compare: bool = True
    ) -> StreamingResponse:
        return sse(lab.query(user, q, answer, compare))

    @app.get("/api/lab-graph")
    async def lab_graph(user: str, ghosts: bool = False) -> dict[str, Any]:
        return await lab.graph(user, ghosts)

    return app
