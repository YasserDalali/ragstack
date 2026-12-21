"""Hybrid lab on real Postgres: the map and every step respect the ACL, projects list what each method can
use, and settings change the LLM without ever echoing a key."""

import pytest

from tests.integration.test_graph_acl import graph_container  # noqa: F401
from tests.integration.test_lab import client, events  # noqa: F401

pytestmark = pytest.mark.integration


async def index_hybrid_only(client):  # noqa: F811
    r = await client.get("/api/index", params={"graph": "false"})
    assert [e for e, _ in events(r.text) if e == "error"] == []


async def test_map_holds_only_the_documents_the_user_may_read(client):  # noqa: F811
    await index_hybrid_only(client)
    alice = (await client.get("/api/hybrid-map", params={"user": "alice"})).json()
    carol = (await client.get("/api/hybrid-map", params={"user": "carol"})).json()
    assert {n["source"] for n in alice["nodes"]} == {"alice.md"}
    assert {n["source"] for n in carol["nodes"]} == {"alice.md", "acme.md"}
    assert (alice["hidden"], carol["hidden"]) == (1, 0)


async def test_every_step_is_clean_for_a_restricted_user(client):  # noqa: F811
    await index_hybrid_only(client)
    r = await client.get("/api/hybrid-ask", params={"user": "alice", "q": "Where is Acme based?"})
    ev = dict(events(r.text))
    for step in ("map", "embed", "dense", "sparse", "fuse", "result", "audit", "summary", "compare"):
        assert step in ev, step
    assert ev["audit"]["leaks"] == 0
    assert all(h["source"] != "acme.md" for h in ev["fuse"]["chunks"])
    assert ev["compare"]["withheld"] and ev["compare"]["withheld"][0]["source"] == "acme.md"
    carol = dict(
        events((await client.get("/api/hybrid-ask", params={"user": "carol", "q": "Acme Paris"})).text)
    )
    assert "acme.md" in {h["source"] for h in carol["result"]["chunks"]}


async def test_hybrid_indexing_needs_no_graph(client):  # noqa: F811
    await index_hybrid_only(client)
    mine = [
        p for p in (await client.get("/api/projects")).json() if p["documents"] == 2 and p["kind"] == "sample"
    ]
    assert mine and mine[0]["hybrid_ready"] and not mine[0]["graph_ready"]


async def test_adding_a_folder_checks_the_path(client, tmp_path):  # noqa: F811
    assert (await client.post("/api/projects", json={"folder": str(tmp_path / "missing")})).status_code == 400
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("hello")
    ok = await client.post("/api/projects", json={"folder": str(tmp_path / "notes"), "title": "My notes"})
    assert ok.status_code == 200 and ok.json() == {"id": "my-notes"}
    bad = await client.post("/api/projects", json={"folder": str(tmp_path / "notes"), "title": "A"})
    assert bad.status_code == 400  # a one-letter name is not a valid project id


async def test_settings_never_echo_a_key(client):  # noqa: F811
    assert (await client.get("/api/settings")).json()["provider"] in {"claude-code", "anthropic", "offline"}
    assert (
        await client.post("/api/settings", json={"provider": "anthropic", "model": "claude-haiku-5-5"})
    ).status_code == 400
    after = await client.post("/api/settings", json={"provider": "offline", "model": "claude-haiku-5-5"})
    assert after.json()["provider"] == "offline"
    assert "api_key" not in after.text and "sk-" not in after.text
