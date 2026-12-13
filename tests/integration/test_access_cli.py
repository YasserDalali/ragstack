"""The access commands edit the grants of a document that already exists, with no re-ingest."""

import uuid

import psycopg
import pytest
from typer.testing import CliRunner

from ragstack.interfaces.cli.main import app

pytestmark = pytest.mark.integration


def test_cli_changes_grants_on_an_existing_document(database_url, corpus_dir, monkeypatch):
    monkeypatch.setenv("RAGSTACK_DATABASE_URL", database_url)
    monkeypatch.setenv("RAGSTACK_EMBEDDER", "hashing")
    monkeypatch.setenv("RAGSTACK_RERANKER", "lexical")
    monkeypatch.setenv("RAGSTACK_LLM", "scripted")
    tenant = f"t-{uuid.uuid4().hex[:8]}"
    runner = CliRunner()

    def cli(*args: str):
        return runner.invoke(app, [*args, "--tenant", tenant])

    assert cli("user", "dave", "--group", "engineering").exit_code == 0
    added = cli("ingest", str(corpus_dir / "engineering" / "deployment-runbook.md"), "--group", "engineering")
    assert added.exit_code == 0, added.output
    document_id = added.stdout.split("document ")[1].split(" ")[0]

    assert "group engineering" in cli("access", "list", document_id).stdout
    assert "deployment-runbook.md" not in cli("search", "deployctl rollback", "--user", "carol").stdout

    assert "granted user carol" in cli("access", "grant", document_id, "--user", "carol").stdout
    assert "deployment-runbook.md" in cli("search", "deployctl rollback", "--user", "carol").stdout
    assert "revoked user carol" in cli("access", "revoke", document_id, "--user", "carol").stdout
    assert "deployment-runbook.md" not in cli("search", "deployctl rollback", "--user", "carol").stdout
    assert "had no grant" in cli("access", "revoke", document_id, "--user", "carol").stdout

    assert cli("access", "grant", document_id, "--user", "dave").exit_code == 0
    assert cli("access", "revoke", document_id, "--user", "dave").exit_code == 0
    assert "deployment-runbook.md" in cli("search", "deployctl rollback", "--user", "dave").stdout

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("UPDATE documents SET deleted_at=now() WHERE id=%s", (document_id,))
    assert cli("access", "list", document_id).exit_code == 1
    assert cli("access", "grant", document_id, "--user", "carol").exit_code == 1

    assert cli("access", "grant", "missing", "--user", "carol").exit_code == 1
    assert cli("access", "grant", document_id).exit_code == 2
