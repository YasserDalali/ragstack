"""The `ragstack models` commands, run as a user runs them: the real CLI against its own database."""

import uuid

import psycopg
import pytest
from typer.testing import CliRunner

from ragstack.infrastructure.embeddings.hashing import HashingEmbedder
from ragstack.interfaces.cli.main import app

pytestmark = pytest.mark.integration

runner = CliRunner()


@pytest.fixture
def db(database_url, monkeypatch):
    """A database migrated by the CLI on the 4-dim hashing model, holding one document of three chunks."""
    name = f"cli_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    url = database_url.rsplit("/", 1)[0] + f"/{name}"
    env = {"DATABASE_URL": url, "EMBEDDER": "hashing", "EMBEDDING_DIMENSION": "4", "LLM": "scripted"}
    for key, value in env.items():
        monkeypatch.setenv(f"RAGSTACK_{key}", value)
    migrated = runner.invoke(app, ["migrate"])
    assert migrated.exit_code == 0, migrated.output + repr(migrated.exception)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("INSERT INTO documents (id, tenant_id, source_name) VALUES ('d1', 't', 'a.md')")
        for i in range(3):
            conn.execute(
                "INSERT INTO chunks (id, document_id, idx, text) VALUES (%s, 'd1', %s, %s)",
                (f"c{i}", i, f"chunk number {i}"),
            )
            conn.execute("INSERT INTO chunk_emb_1 (chunk_id, embedding) VALUES (%s, '[1,0,0,0]')", (f"c{i}",))
        yield conn
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def models(*args: str) -> str:
    """Output of `ragstack models ...`, which must succeed."""
    result = runner.invoke(app, ["models", *args])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result.stdout


def test_list_shows_how_many_of_the_chunks_each_model_has_embedded(db):
    assert "1  active    hashing (4 dims)  3/3 vectors" in models("list")

    db.execute("DELETE FROM chunk_emb_1 WHERE chunk_id = 'c0'")

    assert "1  active    hashing (4 dims)  2/3 vectors" in models("list")


def test_reembed_with_the_active_model_configured_fills_in_its_missing_vectors(db):
    db.execute("DELETE FROM chunk_emb_1 WHERE chunk_id = 'c0'")

    out = models("reembed")

    assert "embedded 1 chunks" in out and "Next:" not in out  # already active: nothing to activate
    assert "1  active    hashing (4 dims)  3/3 vectors" in models("list")


def test_a_whole_switch_from_reembed_to_drop(db, monkeypatch):
    monkeypatch.setattr(HashingEmbedder, "name", "hashing-v2")  # the name is the model's identity
    monkeypatch.setenv("RAGSTACK_EMBEDDING_DIMENSION", "8")

    assert "Next: ragstack models activate" in models("reembed")
    assert "2  building  hashing-v2 (8 dims)  3/3 vectors" in models("list")
    assert "hashing-v2 is active" in models("activate")
    listing = models("list")
    assert "1  retired   hashing (4 dims)  3/3 vectors" in listing
    assert "2  active    hashing-v2 (8 dims)  3/3 vectors" in listing

    models("drop", "hashing")

    assert models("list").strip() == "2  active    hashing-v2 (8 dims)  3/3 vectors"
