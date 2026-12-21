"""The lab's buttons against real Postgres: index streams progress, ask reports time and a clean leak audit,
and the unrestricted comparison shows what the ACL withheld."""

import json

import httpx
import pytest

from ragstack.domain.ports import Completion
from ragstack.interfaces.viz.app import create_app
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
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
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
    assert got["audit"]["leaks"] == 0 and got["audit"]["hidden_passages"] == 1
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
