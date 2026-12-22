"""Hybrid lab on real Postgres: the map and every step respect the ACL, projects list what each method can
use, and settings change the LLM without ever echoing a key."""

from pathlib import Path

import pytest

from ragstack.interfaces.viz.datasets import mixed_acl
from ragstack.interfaces.viz.sample import load_sample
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
    mine = [p for p in (await client.get("/api/projects")).json() if p["title"] == "HippoRAG 2 example"]
    assert mine and mine[0]["method"] == "graph" and mine[0]["chunks"] > 0 and mine[0]["needs_graph"]


async def test_adding_a_folder_checks_the_path(client, tmp_path):  # noqa: F811
    assert (await client.post("/api/projects", json={"folder": str(tmp_path / "missing")})).status_code == 400
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("hello")
    ok = await client.post(
        "/api/projects", json={"folder": str(tmp_path / "notes"), "title": "My notes", "method": "hybrid"}
    )
    assert ok.status_code == 200 and ok.json() == {"id": "my-notes"}
    listed = {p["id"]: p for p in (await client.get("/api/projects")).json()}
    assert listed["my-notes"]["method"] == "hybrid"  # the project remembers its method
    dup = await client.post("/api/projects", json={"folder": str(tmp_path / "notes"), "title": "My notes"})
    assert dup.status_code == 400
    bad = await client.post("/api/projects", json={"folder": str(tmp_path / "notes"), "title": "A"})
    assert bad.status_code == 400  # a one-letter name is not a valid project id
    wrong = await client.post("/api/projects", json={"source": "sample", "title": "Other", "method": "magic"})
    assert wrong.status_code == 400


async def test_a_sample_project_can_be_made_for_either_method(client):  # noqa: F811
    r = await client.post(
        "/api/projects", json={"source": "sample", "title": "Graph copy", "method": "graph"}
    )
    assert r.json() == {"id": "graph-copy"}
    listed = {p["id"]: p for p in (await client.get("/api/projects")).json()}
    assert listed["graph-copy"]["method"] == "graph" and listed["graph-copy"]["source"] == "dataset"


async def test_settings_never_echo_a_key(client):  # noqa: F811
    assert (await client.get("/api/settings")).json()["provider"] in {"claude-code", "anthropic", "offline"}
    assert (
        await client.post("/api/settings", json={"provider": "anthropic", "model": "claude-haiku-5-5"})
    ).status_code == 400
    after = await client.post("/api/settings", json={"provider": "offline", "model": "claude-haiku-5-5"})
    assert after.json()["provider"] == "offline"
    assert "api_key" not in after.text and "sk-" not in after.text


async def test_datasets_are_offered_and_can_start_a_project(client):  # noqa: F811
    catalog = (await client.get("/api/datasets")).json()
    assert catalog and catalog[0]["id"] == "graph-sample"
    made = await client.post(
        "/api/projects", json={"source": "dataset", "dataset": "graph-sample", "title": "From catalog"}
    )
    assert made.json() == {"id": "from-catalog"}
    missing = await client.post(
        "/api/projects", json={"source": "dataset", "dataset": "nope", "title": "Never made"}
    )
    assert missing.status_code == 400


async def test_examples_stay_and_other_projects_can_be_deleted(client):  # noqa: F811
    listed = {p["id"]: p for p in (await client.get("/api/projects")).json()}
    assert listed["hybrid-example"]["example"] and listed["hybrid-example"]["method"] == "hybrid"
    for keep in [p["id"] for p in listed.values() if p["example"]]:
        assert (await client.delete(f"/api/projects/{keep}")).status_code == 403
    await client.post(
        "/api/projects", json={"source": "dataset", "dataset": "graph-sample", "title": "Scratch"}
    )
    assert (await client.delete("/api/projects/scratch")).status_code == 200
    assert "scratch" not in {p["id"] for p in (await client.get("/api/projects")).json()}


async def test_the_mixed_example_uses_every_kind_of_grant():
    sample = load_sample(Path("evals/graph-sample"))
    mixed = mixed_acl(sample, "hybrid-example")
    acls = {d.acl for d in mixed.docs}
    assert (
        "nobody" in acls and any(a.startswith("user:") for a in acls) and any(", group:" in a for a in acls)
    )
    direct = next(d for d in mixed.docs if d.users)
    readers = [u.id for u in mixed.users if direct.readable_by(u.id, u.groups)]
    assert readers == ["user-direct"]  # a named grant reaches one user and no group does


async def test_who_can_read_a_document_and_examples_keep_theirs(client):  # noqa: F811
    r = await client.get("/api/doc", params={"name": "acme.md"})
    assert r.json()["readers"] == ["carol"]
    gone = await client.delete("/api/doc", params={"project": "hybrid-example", "name": "acme.md"})
    assert gone.status_code == 403
