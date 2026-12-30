"""`ragstack graph build` and the checks around it, run as a user runs them, on its own database."""

import json
import uuid

import psycopg
import pytest
from typer.testing import CliRunner

from ragstack.domain.ports import Completion
from ragstack.infrastructure.di.container import Container
from ragstack.interfaces.cli.main import app

pytestmark = pytest.mark.integration

runner = CliRunner()


class TripleLLM:
    """Writes one triple per passage; every call is 100 tokens in and 10 out."""

    name = "triples"

    async def complete(self, messages, max_tokens=1024, temperature=0.0):
        return Completion('{"triples": [["Acme", "makes", "tnt"]]}', input_tokens=100, output_tokens=10)


def cli(*args: object) -> str:
    result = runner.invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result.output


@pytest.fixture
def docs(database_url, monkeypatch, tmp_path):
    """Two documents ingested without the graph."""
    name = f"cli_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    url = database_url.rsplit("/", 1)[0] + f"/{name}"
    env = {"DATABASE_URL": url, "EMBEDDER": "hashing", "RERANKER": "lexical", "LLM": "scripted"}
    for key, value in env.items():
        monkeypatch.setenv(f"RAGSTACK_{key}", value)
    monkeypatch.setattr(Container, "llm", TripleLLM())
    files = [tmp_path / f"{i}.txt" for i in range(2)]
    for f in files:
        f.write_text(f"Acme makes tnt in plant {f.stem}.")
    cli("ingest", *files, "--everyone")
    yield files
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def test_build_adds_the_missing_graph_once_and_writes_down_what_it_cost(docs, tmp_path):
    stats = tmp_path / "stats.json"

    assert "graph built for 2 chunks" in cli("graph", "build", "--index-stats", stats)
    assert "graph built for 0 chunks" in cli("graph", "build", "--index-stats", stats)

    spent = json.loads(stats.read_text())
    assert (spent["index_tokens_in"], spent["index_tokens_out"]) == (400, 40)  # two calls for each chunk
    assert spent["index_seconds"] > 0 and spent["index_cost_usd"] == pytest.approx(0.0018)


def test_eval_refuses_a_graph_config_until_the_graph_is_there(docs, tmp_path):
    golden, config = tmp_path / "golden.jsonl", tmp_path / "graph.yaml"
    golden.write_text(json.dumps({"id": "q", "question": "What does Acme make?", "user_id": "ann"}) + "\n")
    config.write_text("name: g\ngraph: {enabled: true}\n")
    args = ("eval", golden, "--config", config, "--out", tmp_path / "runs")

    refused = runner.invoke(app, [str(a) for a in args])
    assert refused.exit_code == 1 and "ragstack graph build" in refused.output

    cli("graph", "build")
    assert "✓ g:" in cli(*args)
