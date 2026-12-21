import json

import pytest
from evals.multihop import acl, prepare, sources


def fake_load(dataset, raw_dir):
    passages = [sources.Passage(f"{dataset}-{i:05d}", f"T{i}", f"text {i}") for i in range(12)]
    questions = [
        sources.Question(
            id=f"q{i}",
            text=f"question {i}?",
            answers=[f"a{i}"],
            support_titles=[f"T{2 * i}", f"T{2 * i + 1}"],
            context_titles=[f"T{2 * i}", f"T{2 * i + 1}", "T11"],
        )
        for i in range(5)
    ]
    questions.append(sources.Question("bad", "no support?", ["x"], ["Missing"], ["Missing"]))
    return questions, passages


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "load", fake_load)
    out = prepare.build(
        "hotpotqa", "smoke", seed=3, public_share=0.4, raw_dir=tmp_path / "raw", out_root=tmp_path
    )
    return out


def _audience_of_file(out):
    return {f.stem: f.parent.name for f in (out / "corpus").rglob("*.md")}


def test_layout_and_meta(built):
    meta = json.loads((built / "meta.json").read_text())
    assert meta["questions_used"] == 5 and meta["questions_dropped"] == 1
    assert meta["passages"] == 11  # T0..T9 and T11; T10 belongs to no sampled question
    assert sum(meta["audiences"].values()) == 11
    assert meta["cases"] == 10
    assert (built / "golden.jsonl").exists() and (built / "seed.sh").exists()
    assert {d.name for d in (built / "corpus").iterdir()} <= {acl.EVERYONE, *acl.GROUPS}


def test_passage_files_hold_title_and_text(built):
    f = next((built / "corpus").rglob("hotpotqa-00003.md"))
    assert f.read_text() == "# T3\n\ntext 3\n"


def test_golden_cases(built):
    cases = [json.loads(line) for line in (built / "golden.jsonl").read_text().splitlines()]
    assert len({c["id"] for c in cases}) == len(cases) == 10
    where = _audience_of_file(built)
    for c in cases:
        assert c["tenant_id"] == "mh-hotpotqa"
        if "baseline" in c["tags"]:
            assert c["user_id"] == acl.ALL_ACCESS and "forbidden_document_ids" not in c
        elif c.get("should_refuse"):
            assert all(not acl.can_read(c["user_id"], where[d[:-3]]) for d in c["forbidden_document_ids"])
        else:
            assert all(acl.can_read(c["user_id"], where[d[:-3]]) for d in c["relevant_document_ids"])


def test_seed_script(built):
    seed = (built / "seed.sh").read_text()
    assert "T=mh-hotpotqa" in seed
    assert 'user all-access --tenant "$T" --group g1 --group g2 --group g3 --group g4' in seed
    assert 'user user-public --tenant "$T"' in seed
    assert "--everyone" in seed and "--group g1" in seed
    assert str((built / "corpus").resolve()) in seed


def test_same_seed_same_output_and_rebuild_is_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "load", fake_load)
    args = {"seed": 3, "public_share": 0.4, "raw_dir": tmp_path / "raw", "out_root": tmp_path}
    a = prepare.build("hotpotqa", "smoke", **args)
    first = (a / "golden.jsonl").read_text()
    stale = a / "corpus" / "everyone" / "stale.md"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("old")
    b = prepare.build("hotpotqa", "smoke", **args)
    assert (b / "golden.jsonl").read_text() == first
    assert not stale.exists()


def test_cli_rejects_unknown_dataset():
    with pytest.raises(SystemExit):
        prepare.main(["nope"])
