"""The lab's buttons against real Postgres: index streams progress, ask reports time and a clean leak audit,
and the unrestricted comparison shows what the ACL withheld."""

import asyncio
import json
import uuid
from dataclasses import replace

import httpx
import pytest

from ragstack.domain.models import Principal
from ragstack.domain.ports import Completion
from ragstack.domain.services.graph import phrase_id
from ragstack.infrastructure.repositories.graph import PostgresGraph
from ragstack.infrastructure.repositories.search import PostgresHybridSearch
from ragstack.interfaces.viz import lab as lab_module
from ragstack.interfaces.viz.app import create_app
from ragstack.interfaces.viz.lab import Busy, Lab
from ragstack.interfaces.viz.sample import Sample
from tests.integration.test_graph_acl import RuleLLM, graph_container  # noqa: F401

pytestmark = pytest.mark.integration


class LabLLM(RuleLLM):
    async def complete(self, messages, max_tokens=1024, temperature=0.0):
        first = messages[0].content
        if first.startswith("You grade"):
            return Completion("score: 0.9\nreason: enough", 10, 5)
        if first.startswith("You answer questions strictly"):
            return Completion("Acme is based in Paris [1].", 10, 5)
        return await super().complete(messages, max_tokens, temperature)


@pytest.fixture
async def client(graph_container, tenant, tmp_path):  # noqa: F811
    graph_container.__dict__["llm"] = LabLLM()
    (tmp_path / "public").mkdir()
    (tmp_path / "board").mkdir()
    (tmp_path / "public" / "alice.md").write_text("Alice works at Acme.")
    (tmp_path / "board" / "acme.md").write_text("Acme is based in Paris.")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "tenant": tenant,
                "users": [{"id": "alice", "groups": []}, {"id": "carol", "groups": ["hr"]}],
                "docs": [
                    {"file": "public/alice.md", "everyone": True},
                    {"file": "board/acme.md", "groups": ["hr"]},
                ],
                "questions": [],
            }
        )
    )
    app = create_app(graph_container, tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as c:
        yield c


def events(text: str) -> list[tuple[str, dict]]:
    out, name = [], ""
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            out.append((name, json.loads(line[6:])))
    return out


async def index(client) -> list[tuple[str, dict]]:
    return events((await client.get("/api/index")).text)


async def test_index_streams_each_step_and_reports_totals(client):
    ev = await index(client)
    steps = [s for s, _ in ev]
    assert steps[0] == "start" and steps[-1] == "done"
    assert steps.count("doc_done") == 2 and "ner" in steps and "triples" in steps and "embedded" in steps
    state = (await client.get("/api/state")).json()
    assert state["documents"] == 2 and state["facts"] == 2 and state["users"] == 2
    assert all(d["indexed"] for d in state["docs"])
    again = await index(client)  # idempotent: nothing is indexed twice
    assert [s for s, _ in again].count("doc_skip") == 2
    assert (await client.get("/api/state")).json()["documents"] == 2


async def test_reset_empties_the_tenant(client):
    await index(client)
    state = (await client.post("/api/reset")).json()
    assert state["documents"] == state["facts"] == state["phrases"] == 0


async def test_reset_leaves_a_tenant_the_lab_did_not_make_alone(client, graph_container, tmp_path):  # noqa: F811
    (tmp_path / "real.txt").write_text("Acme makes tnt.")
    real = f"real-{uuid.uuid4().hex[:8]}"
    await graph_container.ingest_document(tmp_path / "real.txt", real, everyone=True)
    for call in (
        client.post("/api/reset", params={"project": real}),
        client.delete(f"/api/projects/{real}"),
        client.delete("/api/doc", params={"project": real, "name": "real.txt"}),
    ):
        assert (await call).status_code == 403
    assert await graph_container.chunks.count(real) == 1


async def test_a_project_that_gained_other_documents_is_left_alone(client, graph_container, tenant, tmp_path):  # noqa: F811
    """The list of projects is a local file, so a name in it can be a real tenant in this database."""
    await index(client)
    (tmp_path / "real.txt").write_text("Acme makes tnt.")
    await graph_container.ingest_document(
        tmp_path / "real.txt", tenant, everyone=True, metadata={"lab": "chemistry"}
    )
    assert (await client.post("/api/reset")).status_code == 403
    assert await graph_container.chunks.count(tenant) == 3


async def test_reset_takes_back_only_what_the_sample_gave(client, graph_container, tenant):  # noqa: F811
    await graph_container.access.ensure_user(tenant, "alice", ["finance"])
    await index(client)
    assert (await client.post("/api/reset")).status_code == 200
    async with graph_container.pool.connection() as conn:
        users = "SELECT id FROM users WHERE tenant_id = %s"
        assert await (await conn.execute(users, (tenant,))).fetchall() == [("alice",)]
    assert (await graph_container.access.resolve(tenant, "alice")).group_ids == {"finance"}


def add_foreign(conn, tenant):
    return conn.execute(
        "INSERT INTO documents (id, tenant_id, source_name) VALUES (gen_random_uuid()::text, %s, 'real.txt')",
        (tenant,),
    )


async def test_reset_sees_a_document_that_is_still_being_saved(client, graph_container, tenant):  # noqa: F811
    await index(client)
    async with graph_container.pool.connection() as conn:
        await add_foreign(conn, tenant)
        reset = asyncio.create_task(client.post("/api/reset"))
        await asyncio.wait({reset}, timeout=0.5)
        assert not reset.done()
    assert (await reset).status_code == 403
    assert await graph_container.chunks.count(tenant) == 2


async def test_reset_gives_up_on_a_long_write(client, graph_container, tenant, monkeypatch):  # noqa: F811
    await index(client)
    monkeypatch.setattr(lab_module, "LOCK_WAIT", "100ms")
    async with graph_container.pool.connection() as conn:
        await add_foreign(conn, tenant)
        assert (await client.post("/api/reset")).status_code == 409
    assert await graph_container.chunks.count(tenant) == 2


async def test_reset_waits_its_turn_while_the_same_project_is_indexed(client, graph_container):  # noqa: F811
    going, go_on = asyncio.Event(), asyncio.Event()

    class SlowLLM(LabLLM):
        async def complete(self, messages, max_tokens=1024, temperature=0.0):
            going.set()
            await go_on.wait()
            return await super().complete(messages, max_tokens, temperature)

    graph_container.__dict__["llm"] = SlowLLM()
    job = asyncio.create_task(index(client))
    await asyncio.wait_for(going.wait(), 10)
    assert (await client.post("/api/reset")).status_code == 409
    assert [s for s, _ in await index(client)] == ["error"]
    go_on.set()
    assert [s for s, _ in await job][-1] == "done"
    assert (await client.post("/api/reset")).status_code == 200


async def test_the_visible_graph_leaves_out_what_the_user_cannot_read(client):
    await index(client)
    g = (await client.get("/api/lab-graph", params={"user": "alice"})).json()
    labels = {n["label"] for n in g["nodes"]}
    assert "alice.md" in labels and labels.isdisjoint({"acme.md", "Paris"})


async def test_ask_as_unprivileged_user_withholds_and_leaks_nothing(client):
    await index(client)
    ev = events(
        (
            await client.get(
                "/api/ask", params={"user": "alice", "q": "Where is the employer of Alice based?"}
            )
        ).text
    )
    got = dict(ev)
    assert [s for s, _ in ev][-1] == "done" and "error" not in got
    assert got["audit"]["leaks"] == 0 and got["audit"]["hidden_documents"] == 1
    assert got["summary"]["total_ms"] >= 0 and got["summary"]["llm_calls"] >= 2
    assert {"filter", "subgraph", "grade", "answer"} <= set(got)
    assert [w["source"] for w in got["compare"]["withheld"]] == ["acme.md"]


async def test_ask_as_group_member_sees_everything_and_withholds_nothing(client):
    await index(client)
    got = dict(
        events(
            (
                await client.get(
                    "/api/ask", params={"user": "carol", "q": "Where is the employer of Alice based?"}
                )
            ).text
        )
    )
    assert got["audit"]["leaks"] == 0 and got["compare"]["same_as_all"] is True
    assert got["answer"]["refused"] is False and got["answer"]["citations"]


async def test_ghost_graph_marks_what_the_user_cannot_see(client):
    await index(client)
    g = (await client.get("/api/lab-graph", params={"user": "alice", "ghosts": "true"})).json()
    hidden = {n["label"] for n in g["nodes"] if n["hidden"]}
    assert "acme.md" in hidden and "Paris" in hidden
    assert "Alice" not in hidden


async def test_the_audit_sees_a_document_of_another_tenant(client, graph_container, tmp_path, monkeypatch):  # noqa: F811
    await index(client)
    (tmp_path / "s.txt").write_text("Acme is based in Paris.")
    other = f"other-{uuid.uuid4().hex[:8]}"
    await graph_container.ingest_document(tmp_path / "s.txt", other, everyone=True)
    theirs = Principal(tenant_id=other, user_id="alice")
    search = PostgresHybridSearch.search

    async def broken(self, principal, *args, **kwargs):  # a search that forgot whose question it is
        return await search(self, theirs, *args, **kwargs)

    monkeypatch.setattr(PostgresHybridSearch, "search", broken)
    got = dict(events((await client.get("/api/ask", params={"user": "alice", "q": "Where is Acme?"})).text))
    leaked = {c["name"]: c["leaked"] for c in got["audit"]["checks"]}
    assert leaked["Dense candidates"] == ["s.txt"] and got["audit"]["leaks"] > 0


async def test_the_audit_sees_an_edge_to_a_hidden_entity(client, graph_container, tenant, monkeypatch):  # noqa: F811
    await index(client)
    acme, paris = phrase_id(tenant, "Acme"), phrase_id(tenant, "Paris")
    subgraph = PostgresGraph.subgraph

    async def broken(self, principal):
        sub = await subgraph(self, principal)
        return replace(sub, synonym_edges=[(acme, paris, 0.9)])

    monkeypatch.setattr(PostgresGraph, "subgraph", broken)
    got = dict(events((await client.get("/api/ask", params={"user": "alice", "q": "Where is Acme?"})).text))
    leaked = {c["name"]: c["leaked"] for c in got["audit"]["checks"]}
    assert leaked["Graph loaded for PageRank"] == leaked["PageRank mass"] == ["paris"]


async def test_a_document_nobody_was_granted_counts_as_withheld(client, graph_container, tenant):  # noqa: F811
    await index(client)
    async with graph_container.pool.connection() as conn:
        await conn.execute(
            "DELETE FROM access_grants WHERE document_id IN "
            "(SELECT id FROM documents WHERE tenant_id = %s AND source_name = 'acme.md')",
            (tenant,),
        )
    got = dict(events((await client.get("/api/ask", params={"user": "carol", "q": "Where is Acme?"})).text))
    assert got["compare"]["same_as_all"] is False
    assert [w["source"] for w in got["compare"]["withheld"]] == ["acme.md"]


async def test_a_closed_page_frees_the_project_only_once_the_job_is_over(graph_container, tenant):  # noqa: F811
    lab = Lab(graph_container, Sample(tenant, [], []))
    over = asyncio.Event()

    async def work(emit):
        emit("start", {})
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            over.set()

    stream = lab._stream(work, writes=True)
    assert (await anext(stream))[0] == "start"
    await stream.aclose()
    with pytest.raises(Busy):
        _ = lab.lock
    await asyncio.wait_for(over.wait(), 5)
    await asyncio.sleep(0)
    assert not lab.lock.locked()
