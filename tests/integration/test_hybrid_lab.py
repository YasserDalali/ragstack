"""Hybrid lab on real Postgres: the map and every step respect the ACL, projects list what each method can
use, and settings change the LLM without ever echoing a key."""

import json
import uuid
from pathlib import Path

import pytest

from ragstack.interfaces.viz.datasets import mixed_acl
from ragstack.interfaces.viz.projects import Projects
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


async def test_settings_never_echo_a_key(client, graph_container):  # noqa: F811
    body = {"provider": "anthropic", "model": "claude-haiku-5-5"}
    assert (await client.post("/api/settings", json=body)).status_code == 400  # no key yet
    graph_container.settings.anthropic_api_key = "sk-test-secret"
    status = await client.get("/api/settings")
    offline = await client.post("/api/settings", json={**body, "provider": "offline"})
    assert offline.json()["provider"] == "offline" and offline.json()["active"] == "scripted"
    assert "secret" not in status.text + offline.text


async def test_settings_name_the_model_that_really_runs(client, graph_container):  # noqa: F811
    for name, provider in (
        ("google:gemini-3.5-flash-lite", "server"),
        ("claude-code:claude-haiku-5-5", "claude-code"),
        ("scripted", "offline"),
    ):
        graph_container.llm.name = name
        got = (await client.get("/api/settings")).json()
        assert (got["provider"], got["active"]) == (provider, name)


async def test_a_folder_cannot_bring_in_files_from_outside_it(client, tmp_path):  # noqa: F811
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("hello")
    (folder / "x.md").symlink_to(tmp_path / "secret.txt")
    made = await client.post("/api/projects", json={"folder": str(folder), "title": f"F {tmp_path.name}"})
    docs = (await client.get("/api/sample", params={"project": made.json()["id"]})).json()["docs"]
    assert [d["name"] for d in docs] == ["a.md"]
    for i, file in enumerate(("../secret.txt", "missing.md")):
        manifest = {"tenant": "t", "users": [], "docs": [{"file": file, "everyone": True}]}
        (folder / "manifest.json").write_text(json.dumps(manifest))
        r = await client.post("/api/projects", json={"folder": str(folder), "title": f"Bad {i}"})
        assert r.status_code == 400


async def test_a_deleted_document_stays_deleted_and_the_project_ready(client, tmp_path):  # noqa: F811
    folder = tmp_path / "docs"
    folder.mkdir()
    for name in ("a", "b"):
        (folder / f"{name}.md").write_text(f"text {name}")
    made = await client.post("/api/projects", json={"folder": str(folder), "title": f"D {uuid.uuid4().hex}"})
    p = {"project": made.json()["id"]}

    async def listed():
        return next(x for x in (await client.get("/api/projects")).json() if x["id"] == p["project"])

    assert not (await listed())["ready"]
    await client.get("/api/index", params={**p, "graph": "false"})
    assert (await client.delete("/api/doc", params={**p, "name": "a.md"})).status_code == 200
    await client.get("/api/index", params={**p, "graph": "false"})  # does not bring it back
    now = await listed()
    assert (now["ready"], now["documents"], now["chunks"]) == (True, 1, 1)
    assert (await client.delete(f"/api/projects/{p['project']}")).status_code == 200


async def test_a_project_whose_folder_is_away_is_remembered(graph_container, tmp_path):  # noqa: F811
    bundle, folder = tmp_path / "bundle", tmp_path / "docs"
    bundle.mkdir()
    folder.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"tenant": "ex", "users": [], "docs": []}))
    (folder / "a.md").write_text("hello")
    mine = await Projects(graph_container, bundle).add("folder", "hybrid", "Mine", str(folder))
    folder.rename(tmp_path / "away")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "b.md").write_text("hello")
    await Projects(graph_container, bundle).add("folder", "hybrid", "Other", str(tmp_path / "other"))
    (tmp_path / "away").rename(folder)
    assert [d.name for d in (await Projects(graph_container, bundle).lab(mine)).sample.docs] == ["a.md"]


def folder_project(path: Path, group: str) -> None:
    path.mkdir(exist_ok=True)
    (path / "a.md").write_text("hello")
    users = [{"id": "alice", "groups": [group]}]
    docs = [{"file": "a.md", "groups": [group]}]
    (path / "manifest.json").write_text(json.dumps({"tenant": "x", "users": users, "docs": docs}))


async def test_a_changed_manifest_leaves_no_old_group_behind(graph_container, tmp_path):  # noqa: F811
    bundle, folder = tmp_path / "bundle", tmp_path / "docs"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"tenant": "ex", "users": [], "docs": []}))
    folder_project(folder, "hr")
    title = f"p-{uuid.uuid4().hex[:8]}"
    mine = await Projects(graph_container, bundle).add("folder", "hybrid", title, str(folder))
    async for _ in (await Projects(graph_container, bundle).lab(mine)).index(graph=False):
        pass
    folder_project(folder, "sales")
    again = Projects(graph_container, bundle)
    await again.reset(mine)
    async for _ in (await again.lab(mine)).index(graph=False):
        pass
    assert (await graph_container.access.resolve(mine, "alice")).group_ids == {"sales"}
    await again.delete(mine)
    assert await again.add("folder", "hybrid", title, str(folder)) == mine  # nothing of it was left


async def test_a_reset_without_the_folder_keeps_groups_the_lab_never_gave(graph_container, tmp_path):  # noqa: F811
    bundle, folder = tmp_path / "bundle", tmp_path / "docs"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"tenant": "ex", "users": [], "docs": []}))
    folder_project(folder, "hr")
    first = Projects(graph_container, bundle)
    mine = await first.add("folder", "hybrid", f"p-{uuid.uuid4().hex[:8]}", str(folder))
    async for _ in (await first.lab(mine)).index(graph=False):
        pass
    await graph_container.access.ensure_user(mine, "bob", ["finance"])
    folder.rename(tmp_path / "away")
    await Projects(graph_container, bundle).reset(mine)
    assert (await graph_container.access.resolve(mine, "bob")).group_ids == {"finance"}
    assert (await graph_container.access.resolve(mine, "alice")).group_ids == frozenset()


async def test_a_document_from_elsewhere_cannot_be_deleted_here(client, graph_container, tmp_path):  # noqa: F811
    (tmp_path / "real.txt").write_text("Acme makes tnt.")
    real = f"real-{uuid.uuid4().hex[:8]}"
    await graph_container.ingest_document(
        tmp_path / "real.txt", real, everyone=True, metadata={"lab": "chemistry"}
    )
    r = await client.delete("/api/doc", params={"project": real, "name": "real.txt"})
    assert r.status_code == 403
    assert await graph_container.chunks.count(real) == 1


def test_two_documents_with_one_name_are_refused(tmp_path):
    for group in ("public", "hr"):
        (tmp_path / group).mkdir()
        (tmp_path / group / "notes.md").write_text(group)
    docs = [{"file": "public/notes.md", "everyone": True}, {"file": "hr/notes.md", "groups": ["hr"]}]
    (tmp_path / "manifest.json").write_text(json.dumps({"tenant": "t", "users": [], "docs": docs}))
    with pytest.raises(ValueError, match=r"notes\.md"):
        load_sample(tmp_path)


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
