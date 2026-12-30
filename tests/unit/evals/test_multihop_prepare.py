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
    questions, _ = fake_load("hotpotqa", None)
    context = {q.id: {f"hotpotqa-{int(t[1:]):05d}.md" for t in q.context_titles} for q in questions[:-1]}
    for c in cases:
        unreadable = {d for d in context[c["id"].split("-")[1]] if not acl.can_read(c["user_id"], where[d[:-3]])}
        assert set(c.get("forbidden_document_ids", [])) == unreadable
        assert c["tenant_id"] == "mh-hotpotqa-smoke-s3-p0.4"
        if "baseline" in c["tags"]:
            assert c["user_id"] == acl.ALL_ACCESS and "forbidden_document_ids" not in c
        elif c.get("should_refuse"):
            assert all(not acl.can_read(c["user_id"], where[d[:-3]]) for d in c["forbidden_document_ids"])
        else:
            assert all(acl.can_read(c["user_id"], where[d[:-3]]) for d in c["relevant_document_ids"])


def test_seed_script(built):
    seed = (built / "seed.sh").read_text()
    assert "T=mh-hotpotqa-smoke-s3-p0.4\n" in seed
    users = [line for line in seed.splitlines() if line.startswith("$R user ")]
    assert users == [
        '$R user all-access --tenant "$T" --group g1 --group g2 --group g3 --group g4',
        *(f'$R user user-{g} --tenant "$T" --group {g}' for g in ("g1", "g2", "g3", "g4")),
        '$R user user-public --tenant "$T"',
    ]
    corpus = (built / "corpus").resolve()
    ingests = {}  # folder -> the grant its passages get
    for line in seed.splitlines():
        if line.startswith("find "):
            folder, grant = line.split()[1], line.split('--tenant "$T" ')[1].split(" >")[0]
            ingests[folder] = grant
    grants = {acl.EVERYONE: "--everyone", **{g: f"--group {g}" for g in acl.GROUPS}}
    present = {d.name for d in corpus.iterdir()}
    assert ingests == {f"{corpus}/{a}": grant for a, grant in grants.items() if a in present}


def test_seed_script_names_only_folders_that_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "load", fake_load)
    out = prepare.build("hotpotqa", "smoke", public_share=1.0, raw_dir=tmp_path / "raw", out_root=tmp_path)
    assert (out / "seed.sh").read_text().count("find ") == 1
    with pytest.raises(ValueError, match="public share"):
        prepare.build("hotpotqa", "smoke", public_share=1.2, raw_dir=tmp_path / "raw", out_root=tmp_path)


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


def test_support_is_matched_by_text_when_titles_repeat(tmp_path, monkeypatch):
    """MuSiQue has several passages per title; only the one the question names is gold or locked."""

    def load(dataset, raw_dir):
        passages = [sources.Passage(f"m-{i}", "Paris", f"text {i}") for i in range(3)]
        question = sources.Question("q", "?", ["a"], ["Paris"], ["Paris"], [("Paris", "text 1")])
        gone = sources.Question("gone", "?", ["a"], ["Paris"], ["Paris"], [("Paris", "not in the corpus")])
        return [question, gone], passages

    monkeypatch.setattr(sources, "load", load)
    out = prepare.build("musique", "full", raw_dir=tmp_path / "raw", out_root=tmp_path)
    cases = [json.loads(line) for line in (out / "golden.jsonl").read_text().splitlines()]
    assert cases[0]["relevant_document_ids"] == ["m-1.md"]
    assert "n_support=1" in cases[1]["tags"]
    assert json.loads((out / "meta.json").read_text())["questions_dropped"] == 1


@pytest.mark.parametrize(("title", "text"), [("T", "Paris it is"), ("Paris", "a city, part")])
def test_the_build_leaves_refusal_unscored_when_a_readable_passage_states_the_answer(
    tmp_path, monkeypatch, title, text
):
    def load(dataset, raw_dir):
        passages = [sources.Passage(f"m-{i}", f"{title} {i}", text) for i in range(40)]
        questions = [
            sources.Question(
                f"q{i}", "where?", ["Paris"], *[[f"{title} {i}", f"{title} {i + 1}"]] * 2
            )
            for i in range(39)
        ]
        return questions, passages

    monkeypatch.setattr(sources, "load", load)
    out = prepare.build("2wiki", "full", raw_dir=tmp_path / "raw", out_root=tmp_path)
    cases = [json.loads(line) for line in (out / "golden.jsonl").read_text().splitlines()]
    half_locked = [c for c in cases if "restricted" in c["tags"] and "n_locked=1" in c["tags"]]
    assert half_locked and all(c["should_refuse"] is None for c in half_locked)


def test_every_build_gets_its_own_tenant(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "load", fake_load)
    tenants = set()
    for size, seed, share in [("smoke", 3, 0.4), ("sample", 3, 0.4), ("smoke", 4, 0.4), ("smoke", 3, 0.8)]:
        out = prepare.build(
            "hotpotqa", size, seed=seed, public_share=share, raw_dir=tmp_path / "raw", out_root=tmp_path
        )
        tenants.add(json.loads((out / "golden.jsonl").read_text().splitlines()[0])["tenant_id"])
    assert len(tenants) == 4


def test_cli_rejects_unknown_dataset():
    with pytest.raises(SystemExit):
        prepare.main(["nope"])
