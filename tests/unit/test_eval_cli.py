import asyncio
import json

import pytest
import typer

from ragstack.domain.models import EvalRun
from ragstack.interfaces.cli.commands import evaluate


@pytest.fixture
def ran(monkeypatch):
    """Ids of the cases that reach the runner; no database."""
    ids: list[str] = []

    class Fake:
        def with_config(self, config):
            return self

        def eval_runner(self):
            return self

        async def run(self, name, config, cases, stats):
            ids.extend(c.id for c in cases)
            return EvalRun(name=name, config=config)

    def run(go):
        asyncio.run(go(Fake()))

    monkeypatch.setattr(evaluate, "run", run)
    return ids


def call(tmp_path, tag: list[str]) -> None:
    golden = tmp_path / "golden.jsonl"
    tags = {"a": ["musique", "baseline"], "b": ["musique", "restricted"], "c": ["popqa", "restricted"]}
    golden.write_text(
        "\n".join(json.dumps({"id": i, "question": "q", "user_id": "u", "tags": t}) for i, t in tags.items())
    )
    evaluate.evaluate(golden, config=[], tag=tag, out=tmp_path, fail_on_leak=True, index_stats=None)


@pytest.mark.parametrize(
    ("tag", "expected"), [([], "abc"), (["restricted"], "bc"), (["musique", "restricted"], "b")]
)
def test_only_the_cases_with_every_given_tag_run(ran, tmp_path, tag, expected):
    call(tmp_path, tag)
    assert "".join(ran) == expected


def test_a_tag_that_no_case_carries_is_an_error(ran, tmp_path):
    with pytest.raises(typer.BadParameter):
        call(tmp_path, ["restrcted"])
    assert ran == []
