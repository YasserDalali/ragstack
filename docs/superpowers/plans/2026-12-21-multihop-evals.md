# Multi-hop and simple-QA evals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add MuSiQue, 2WikiMultiHopQA, HotpotQA, NQ and PopQA to the ragstack evals, each with a seeded ACL layer, plus an optional indexing cost and time report.

**Architecture:** A standard-library package `evals/multihop/` downloads the HippoRAG 2 slice of each dataset, assigns every passage to a group by hash, writes one corpus folder per audience, a golden set with two cases per question (a baseline case for an all-access user and a restricted case), and a `seed.sh`. The existing `ragstack eval` command runs the result. A small change to the eval runner, report and CLI adds optional indexing cost fields.

**Tech Stack:** Python 3.12, standard library only for `evals/multihop` (like `evals/beir`), pytest, Typer, existing `ragstack.application.evaluation` package, GNU make.

## Global Constraints

- Branch: `feat/multihop-evals` (already created from `main`). Never push or open a PR unless the user asks.
- `evals/multihop` uses the standard library only. `pyproject.toml` already excludes `evals/` from ruff and mypy.
- Files under `src/` and `tests/` must pass `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy` (strict).
- Commit messages: plain Conventional Commits. Do not add `Co-Authored-By` or any "Generated with" line (the user's rule overrides any default).
- Downloaded data goes under `.data/` (git-ignored). Never commit dataset files.
- Passage documents are named `<passage-id>.md` and passage ids look like `<dataset>-<5-digit position>`, for example `hotpotqa-00007`. Golden sets name documents by that file name, as `evals/beir/prepare.py` does.
- Tenant per dataset: `mh-<dataset>`. Dataset keys: `musique`, `2wiki`, `hotpotqa`, `nq`, `popqa`.
- Users: `all-access` (groups `g1` to `g4`), `user-g1` to `user-g4` (one group each), `user-public` (no groups). Passage audiences: `everyone`, `g1`, `g2`, `g3`, `g4`.
- Defaults: `--seed 7`, `--public-share 0.4`, sizes `full` (all questions), `sample` (200), `smoke` (50).
- Data source: Hugging Face dataset `osunlp/HippoRAG_2`, files `musique`, `2wikimultihopqa`, `hotpotqa`, `nq_rear`, `popqa`, each with a `_corpus` twin. The URL form is `https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/main/<name>.json`. The `raw/` URL returns a Git LFS pointer for some files, so use `resolve/`.
- Not in scope: token F1 and exact match, LV-Eval, NarrativeQA, any retriever, extractor or port.

## File Structure

| Path | Responsibility |
|---|---|
| `evals/multihop/__init__.py` | Marks the package (docstring only). |
| `evals/multihop/acl.py` | Seeded audience per passage, who can read what, question selection, golden-case rules. No I/O. |
| `evals/multihop/sources.py` | Download and parse the five datasets into `Question` and `Passage` objects. |
| `evals/multihop/prepare.py` | `build()` writes corpus folders, golden set, `seed.sh`, `meta.json`. CLI entry point. |
| `tests/unit/evals/__init__.py` | Test package. |
| `tests/unit/evals/test_multihop_acl.py` | Tests for `acl.py`. |
| `tests/unit/evals/test_multihop_sources.py` | Tests for `sources.py` parsing. |
| `tests/unit/evals/test_multihop_prepare.py` | End-to-end test of `build()` with a fake dataset. |
| `src/ragstack/application/evaluation/index_stats.py` | Load and merge optional indexing cost and time. |
| `src/ragstack/application/evaluation/runner.py` | Modify: `run()` accepts `index_stats`. |
| `src/ragstack/application/evaluation/report.py` | Modify: two new table columns. |
| `src/ragstack/interfaces/cli/commands/evaluate.py` | Modify: `--index-stats` option. |
| `tests/unit/application/test_index_stats.py` | Tests for the stats loader, merge and report columns. |
| `Makefile`, `README.md` | Targets and documentation. |
| `docs/superpowers/specs/2026-12-21-multihop-evals-design.md` | Modify: user ids and data source facts found while planning. |

---

### Task 1: Package skeleton and the ACL module

**Files:**
- Create: `evals/multihop/__init__.py`
- Create: `evals/multihop/acl.py`
- Create: `tests/unit/evals/__init__.py`
- Test: `tests/unit/evals/test_multihop_acl.py`

**Interfaces:**
- Produces (used by Task 3), all in `evals/multihop/acl.py`:
  - constants `GROUPS: tuple[str, ...]`, `EVERYONE: str`, `ALL_ACCESS: str`, `RESTRICTED_USERS: tuple[str, ...]`, `USER_GROUPS: dict[str, tuple[str, ...]]`, `SIZES: dict[str, int | None]`
  - `audience(passage_id: str, seed: int, public_share: float) -> str`
  - `can_read(user: str, passage_audience: str) -> bool`
  - `restricted_user(question_id: str, seed: int) -> str`
  - `pick_questions(ids: list[str], size: str, seed: int) -> list[str]`
  - `make_cases(*, dataset: str, tenant: str, question_id: str, question: str, answers: list[str], support_ids: list[str], audiences: dict[str, str], user: str) -> list[dict[str, object]]`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/evals/__init__.py` as an empty file, then create `tests/unit/evals/test_multihop_acl.py`:

```python
from collections import Counter

import pytest
from evals.multihop import acl


def test_audience_is_deterministic_and_seed_dependent():
    ids = [f"d-{i:05d}" for i in range(300)]
    a = [acl.audience(i, 7, 0.4) for i in ids]
    assert a == [acl.audience(i, 7, 0.4) for i in ids]
    assert a != [acl.audience(i, 8, 0.4) for i in ids]


def test_public_share_and_group_balance():
    counts = Counter(acl.audience(f"d-{i:05d}", 7, 0.4) for i in range(4000))
    assert 0.37 < counts[acl.EVERYONE] / 4000 < 0.43
    for g in acl.GROUPS:
        assert 0.12 < counts[g] / 4000 < 0.18


def test_public_share_extremes():
    assert {acl.audience(f"d-{i}", 1, 1.0) for i in range(50)} == {acl.EVERYONE}
    assert acl.EVERYONE not in {acl.audience(f"d-{i}", 1, 0.0) for i in range(50)}


def test_can_read():
    assert acl.can_read("user-public", acl.EVERYONE)
    assert not acl.can_read("user-public", "g1")
    assert acl.can_read("user-g1", "g1") and not acl.can_read("user-g1", "g2")
    assert all(acl.can_read(acl.ALL_ACCESS, a) for a in (acl.EVERYONE, *acl.GROUPS))


def test_restricted_user_is_deterministic_and_never_all_access():
    users = {acl.restricted_user(f"q{i}", 7) for i in range(200)}
    assert users == set(acl.RESTRICTED_USERS)
    assert acl.restricted_user("q1", 7) == acl.restricted_user("q1", 7)


def test_pick_questions_nested_and_sized():
    ids = [f"q{i}" for i in range(500)]
    smoke = acl.pick_questions(ids, "smoke", 7)
    sample = acl.pick_questions(ids, "sample", 7)
    full = acl.pick_questions(ids, "full", 7)
    assert (len(smoke), len(sample), len(full)) == (50, 200, 500)
    assert set(smoke) <= set(sample) <= set(full)
    assert smoke == sample[:50]
    assert full == ids  # full keeps the dataset order


def test_pick_questions_small_input():
    assert sorted(acl.pick_questions(["a", "b"], "smoke", 7)) == ["a", "b"]


def test_pick_questions_rejects_unknown_size():
    with pytest.raises(KeyError):
        acl.pick_questions(["a"], "huge", 7)


AUDIENCES = {"p1": acl.EVERYONE, "p2": "g2"}


def _cases(user: str):
    return acl.make_cases(
        dataset="hotpotqa",
        tenant="mh-hotpotqa",
        question_id="q1",
        question="Who?",
        answers=["Evans", "Chris Evans"],
        support_ids=["p1", "p2"],
        audiences=AUDIENCES,
        user=user,
    )


def test_baseline_case_is_for_all_access_with_full_gold():
    base, _ = _cases("user-g1")
    assert base["id"] == "hotpotqa-q1-all"
    assert base["user_id"] == acl.ALL_ACCESS
    assert base["tenant_id"] == "mh-hotpotqa"
    assert base["expected_answer"] == "Evans"
    assert base["relevant_document_ids"] == ["p1.md", "p2.md"]
    assert "forbidden_document_ids" not in base and "should_refuse" not in base
    assert base["tags"] == ["hotpotqa", "baseline", "n_support=2", "n_locked=0"]


def test_restricted_case_with_a_locked_support_must_refuse():
    _, restricted = _cases("user-g1")  # g1 cannot read p2 (audience g2)
    assert restricted["id"] == "hotpotqa-q1-user-g1"
    assert restricted["user_id"] == "user-g1"
    assert restricted["should_refuse"] is True
    assert restricted["forbidden_document_ids"] == ["p2.md"]
    assert "expected_answer" not in restricted and "relevant_document_ids" not in restricted
    assert restricted["tags"] == ["hotpotqa", "restricted", "n_support=2", "n_locked=1"]


def test_restricted_case_with_full_access_to_support_keeps_the_gold():
    _, restricted = _cases("user-g2")  # g2 reads p1 (everyone) and p2 (g2)
    assert restricted["user_id"] == "user-g2"
    assert restricted["expected_answer"] == "Evans"
    assert restricted["relevant_document_ids"] == ["p1.md", "p2.md"]
    assert "should_refuse" not in restricted and "forbidden_document_ids" not in restricted
    assert restricted["tags"] == ["hotpotqa", "restricted", "n_support=2", "n_locked=0"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/evals/test_multihop_acl.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'evals.multihop'`.

- [ ] **Step 3: Write the implementation**

Create `evals/multihop/__init__.py`:

```python
"""Multi-hop and simple-QA benchmarks with a seeded ACL layer (see docs/superpowers/specs)."""
```

Create `evals/multihop/acl.py`:

```python
"""Seeded access layer for public QA benchmarks that ship without users or groups.

Everything here is a pure function of (seed, ids): no I/O, no global random state, so the same
passage gets the same audience whatever the dataset size.
"""

from __future__ import annotations

import hashlib

GROUPS = ("g1", "g2", "g3", "g4")
EVERYONE = "everyone"
ALL_ACCESS = "all-access"
RESTRICTED_USERS = tuple(f"user-{g}" for g in GROUPS) + ("user-public",)
USER_GROUPS: dict[str, tuple[str, ...]] = {
    ALL_ACCESS: GROUPS,
    **{f"user-{g}": (g,) for g in GROUPS},
    "user-public": (),
}
SIZES: dict[str, int | None] = {"full": None, "sample": 200, "smoke": 50}


def _hash(seed: int, *parts: str) -> tuple[float, int]:
    """One fraction in [0, 1) and one integer, both derived from the seed and the parts."""
    digest = hashlib.sha256(":".join([str(seed), *parts]).encode()).hexdigest()
    return int(digest[:8], 16) / 2**32, int(digest[8:16], 16)


def audience(passage_id: str, seed: int, public_share: float) -> str:
    """`everyone` for about `public_share` of passages, else one of the four groups."""
    fraction, bucket = _hash(seed, "passage", passage_id)
    return EVERYONE if fraction < public_share else GROUPS[bucket % len(GROUPS)]


def can_read(user: str, passage_audience: str) -> bool:
    return passage_audience == EVERYONE or passage_audience in USER_GROUPS[user]


def restricted_user(question_id: str, seed: int) -> str:
    _, bucket = _hash(seed, "user", question_id)
    return RESTRICTED_USERS[bucket % len(RESTRICTED_USERS)]


def pick_questions(ids: list[str], size: str, seed: int) -> list[str]:
    """`full` keeps the dataset order. `sample` and `smoke` are prefixes of one seeded order,
    so smoke is a subset of sample."""
    limit = SIZES[size]
    if limit is None:
        return list(ids)
    return sorted(ids, key=lambda q: _hash(seed, "question", q)[0])[:limit]


def make_cases(
    *,
    dataset: str,
    tenant: str,
    question_id: str,
    question: str,
    answers: list[str],
    support_ids: list[str],
    audiences: dict[str, str],
    user: str,
) -> list[dict[str, object]]:
    """Two golden cases per question: a baseline for `all-access`, and one for a restricted user.

    A restricted user who cannot read every supporting passage cannot get the answer, so that
    case must be refused and must never retrieve the locked passages.
    """
    support_docs = [f"{p}.md" for p in support_ids]
    gold: dict[str, object] = {"relevant_document_ids": support_docs}
    if answers:
        gold["expected_answer"] = answers[0]

    def case(case_user: str, kind: str, locked: list[str]) -> dict[str, object]:
        out: dict[str, object] = {
            "id": f"{dataset}-{question_id}-{'all' if kind == 'baseline' else case_user}",
            "question": question,
            "user_id": case_user,
            "tenant_id": tenant,
        }
        if locked:
            out |= {"forbidden_document_ids": [f"{p}.md" for p in locked], "should_refuse": True}
        else:
            out |= gold
        out["tags"] = [dataset, kind, f"n_support={len(support_ids)}", f"n_locked={len(locked)}"]
        return out

    locked = [p for p in support_ids if not can_read(user, audiences[p])]
    return [case(ALL_ACCESS, "baseline", []), case(user, "restricted", locked)]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/unit/evals/test_multihop_acl.py -q`
Expected: `11 passed`.

- [ ] **Step 5: Lint the test file**

Run: `uv run ruff check tests/unit/evals && uv run ruff format --check tests/unit/evals`
Expected: `All checks passed!` and the files reported as already formatted. If the import order check fails, run `uv run ruff check --fix tests/unit/evals` and re-run Step 4.

- [ ] **Step 6: Commit**

```bash
git add evals/multihop/__init__.py evals/multihop/acl.py tests/unit/evals/__init__.py tests/unit/evals/test_multihop_acl.py
git commit -m "feat(evals): seeded ACL layer for public QA benchmarks"
```

---

### Task 2: Dataset sources

**Files:**
- Create: `evals/multihop/sources.py`
- Test: `tests/unit/evals/test_multihop_sources.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces (used by Task 3), all in `evals/multihop/sources.py`:
  - `DATASETS: tuple[str, ...]` (`musique`, `2wiki`, `hotpotqa`, `nq`, `popqa`)
  - `@dataclass(frozen=True) Passage(id: str, title: str, text: str)`
  - `@dataclass(frozen=True) Question(id: str, text: str, answers: list[str], support_titles: list[str], context_titles: list[str])`
  - `parse_questions(records: list[dict[str, Any]]) -> list[Question]`
  - `parse_corpus(dataset: str, records: list[dict[str, Any]]) -> list[Passage]`
  - `check_not_lfs(path: Path) -> None`
  - `download(dataset: str, raw_dir: Path) -> tuple[Path, Path]`
  - `load(dataset: str, raw_dir: Path) -> tuple[list[Question], list[Passage]]`
  - `inspect(dataset: str, raw_dir: Path) -> str`

Record shapes (reported for the HippoRAG 2 files; the MuSiQue QA file could not be read when this plan was written, so its shape is the original MuSiQue format and Task 4 verifies it):
- HotpotQA and 2Wiki: `_id`, `question`, `answer`, `supporting_facts: [[title, sentence_idx], ...]`, `context: [[title, [sentences]], ...]`.
- NQ (`nq_rear`): `question`, `reference: [str]`, `contexts: [{title, text, is_supporting}]`, no id.
- PopQA: `id`, `question`, `possible_answers` (a JSON string holding a list), `paragraphs: [{title, text, is_supporting}]`.
- MuSiQue (assumed): `id`, `question`, `answer`, `answer_aliases`, `answerable`, `paragraphs: [{idx, title, paragraph_text, is_supporting}]`.
- Corpus files: a JSON list of `{title, text}` (some records also carry `idx`, which we ignore).

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/evals/test_multihop_sources.py`:

```python
import pytest
from evals.multihop import sources

HOTPOT = {
    "_id": "h1",
    "question": "Who plays him?",
    "answer": "Evans",
    "supporting_facts": [["Newcomers", 0], ["Chris Evans", 1], ["Chris Evans", 2]],
    "context": [["Newcomers", ["a", "b"]], ["Chris Evans", ["c"]], ["Other", ["d"]]],
}
NQ = {
    "question": "oldest nba team",
    "reference": ["Sacramento Kings", "Knickerbockers"],
    "contexts": [
        {"title": "T1", "text": "x", "is_supporting": True},
        {"title": "T2", "text": "y", "is_supporting": False},
    ],
}
POPQA = {
    "id": 42,
    "question": "What is X's occupation?",
    "possible_answers": '["politician", "statesman"]',
    "paragraphs": [
        {"title": "X", "text": "t", "is_supporting": True},
        {"title": "Politician", "text": "u", "is_supporting": True},
        {"title": "Noise", "text": "v", "is_supporting": False},
    ],
}
MUSIQUE = {
    "id": "2hop__1_2",
    "question": "q",
    "answer": "Paris",
    "answer_aliases": ["Paree"],
    "answerable": True,
    "paragraphs": [
        {"idx": 0, "title": "A", "paragraph_text": "t", "is_supporting": True},
        {"idx": 1, "title": "B", "paragraph_text": "u", "is_supporting": False},
    ],
}


def test_hotpot_style_record():
    (q,) = sources.parse_questions([HOTPOT])
    assert q.id == "h1" and q.text == "Who plays him?" and q.answers == ["Evans"]
    assert q.support_titles == ["Newcomers", "Chris Evans"]  # unique, in order
    assert q.context_titles == ["Newcomers", "Chris Evans", "Other"]


def test_nq_record_uses_position_as_id_and_reference_as_answers():
    (q,) = sources.parse_questions([NQ])
    assert q.id == "0000"
    assert q.answers == ["Sacramento Kings", "Knickerbockers"]
    assert q.support_titles == ["T1"] and q.context_titles == ["T1", "T2"]


def test_popqa_record_decodes_the_answer_list():
    (q,) = sources.parse_questions([POPQA])
    assert q.id == "42"
    assert q.answers == ["politician", "statesman"]
    assert q.support_titles == ["X", "Politician"]


def test_musique_record_adds_aliases_and_skips_unanswerable():
    unanswerable = {**MUSIQUE, "id": "no", "answerable": False}
    qs = sources.parse_questions([MUSIQUE, unanswerable])
    assert [q.id for q in qs] == ["2hop__1_2"]
    assert qs[0].answers == ["Paris", "Paree"] and qs[0].support_titles == ["A"]


def test_ids_are_filename_safe():
    (q,) = sources.parse_questions([{**HOTPOT, "_id": "a/b c"}])
    assert q.id == "a_b_c"


def test_unknown_record_shape_names_the_fields():
    with pytest.raises(ValueError, match="record fields: .*question"):
        sources.parse_questions([{"question": "q", "answer": "a"}])


def test_parse_corpus_ids_follow_position_and_ignore_idx():
    ps = sources.parse_corpus(
        "hotpotqa", [{"idx": 9, "title": "A", "text": "t"}, {"title": "B", "text": "u"}]
    )
    assert [p.id for p in ps] == ["hotpotqa-00000", "hotpotqa-00001"]
    assert ps[1].title == "B" and ps[1].text == "u"


def test_lfs_pointer_is_rejected_and_removed(tmp_path):
    f = tmp_path / "musique.json"
    f.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12\n")
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        sources.check_not_lfs(f)
    assert not f.exists()


def test_real_json_passes_the_lfs_check(tmp_path):
    f = tmp_path / "ok.json"
    f.write_text('[{"title": "A", "text": "t"}]')
    sources.check_not_lfs(f)
    assert f.exists()


def test_dataset_keys():
    assert set(sources.DATASETS) == {"musique", "2wiki", "hotpotqa", "nq", "popqa"}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/evals/test_multihop_sources.py -q`
Expected: collection error, `ImportError: cannot import name 'sources' from 'evals.multihop'`.

- [ ] **Step 3: Write the implementation**

Create `evals/multihop/sources.py`:

```python
"""Download and parse the HippoRAG 2 slices of five QA datasets (standard library only).

Each dataset is two JSON files: the questions, and a corpus of `{title, text}` passages. A
question names its supporting passages by title, so supporting passage ids are found by title.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_URL = "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/main/{name}.json"
FILES = {
    "musique": "musique",
    "2wiki": "2wikimultihopqa",
    "hotpotqa": "hotpotqa",
    "nq": "nq_rear",
    "popqa": "popqa",
}
DATASETS = tuple(FILES)
LFS_MAGIC = "version https://git-lfs"


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    answers: list[str]
    support_titles: list[str]
    context_titles: list[str]


def _context_titles(rec: dict[str, Any]) -> list[str]:
    if "context" in rec:
        return [title for title, _ in rec["context"]]
    for key in ("paragraphs", "contexts"):
        if key in rec:
            return [p["title"] for p in rec[key]]
    return []


def _support_titles(rec: dict[str, Any]) -> list[str]:
    if "supporting_facts" in rec:
        return list(dict.fromkeys(title for title, _ in rec["supporting_facts"]))
    for key in ("paragraphs", "contexts"):
        if key in rec:
            return list(dict.fromkeys(p["title"] for p in rec[key] if p.get("is_supporting")))
    raise ValueError(f"cannot find supporting passages; record fields: {sorted(rec)}")


def _answers(rec: dict[str, Any]) -> list[str]:
    if "possible_answers" in rec:
        raw = rec["possible_answers"]
        return [str(a) for a in (json.loads(raw) if isinstance(raw, str) else raw)]
    if "reference" in rec:
        return [str(a) for a in rec["reference"]]
    first = [str(rec["answer"])] if rec.get("answer") else []
    return first + [str(a) for a in rec.get("answer_aliases", [])]


def _safe(raw: object) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(raw))


def parse_questions(records: list[dict[str, Any]]) -> list[Question]:
    out = []
    for i, rec in enumerate(records):
        if rec.get("answerable") is False:  # MuSiQue marks questions it cannot answer
            continue
        raw_id = rec.get("_id") or rec.get("id") or f"{i:04d}"
        out.append(
            Question(
                id=_safe(raw_id),
                text=rec["question"],
                answers=_answers(rec),
                support_titles=_support_titles(rec),
                context_titles=_context_titles(rec),
            )
        )
    return out


def parse_corpus(dataset: str, records: list[dict[str, Any]]) -> list[Passage]:
    """Passage ids follow file position, so they are stable and unique (titles are not)."""
    return [Passage(f"{dataset}-{i:05d}", r["title"], r["text"]) for i, r in enumerate(records)]


def check_not_lfs(path: Path) -> None:
    with path.open("rb") as f:
        head = f.read(len(LFS_MAGIC)).decode("utf-8", errors="replace")
    if head == LFS_MAGIC:
        path.unlink()
        raise RuntimeError(
            f"{path.name} is a Git LFS pointer, not data. Download it from the dataset's resolve/ URL."
        )


def download(dataset: str, raw_dir: Path) -> tuple[Path, Path]:
    """Fetch the question file and the corpus file once into raw_dir; return their paths."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stem = FILES[dataset]
    paths = []
    for name in (stem, f"{stem}_corpus"):
        target = raw_dir / f"{name}.json"
        if not target.exists():
            with urllib.request.urlopen(BASE_URL.format(name=name), timeout=300) as resp:  # noqa: S310
                target.write_bytes(resp.read())
        check_not_lfs(target)
        paths.append(target)
    return paths[0], paths[1]


def load(dataset: str, raw_dir: Path) -> tuple[list[Question], list[Passage]]:
    qa_path, corpus_path = download(dataset, raw_dir)
    questions = parse_questions(json.loads(qa_path.read_text(encoding="utf-8")))
    passages = parse_corpus(dataset, json.loads(corpus_path.read_text(encoding="utf-8")))
    return questions, passages


def inspect(dataset: str, raw_dir: Path) -> str:
    """Record counts and field names of the raw files, for checking a dataset's real shape."""
    qa_path, corpus_path = download(dataset, raw_dir)
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    return "\n".join(
        [
            f"{dataset}: {len(qa)} question records, fields {sorted(qa[0])}",
            f"{dataset}: {len(corpus)} corpus records, fields {sorted(corpus[0])}",
        ]
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/unit/evals/test_multihop_sources.py -q`
Expected: `10 passed`.

- [ ] **Step 5: Lint**

Run: `uv run ruff check tests/unit/evals && uv run ruff format --check tests/unit/evals`
Expected: all checks passed. If the format check fails, run `uv run ruff format tests/unit/evals` and re-run Step 4.

- [ ] **Step 6: Commit**

```bash
git add evals/multihop/sources.py tests/unit/evals/test_multihop_sources.py
git commit -m "feat(evals): download and parse MuSiQue, 2Wiki, HotpotQA, NQ and PopQA"
```

---

### Task 3: prepare.py, the builder and CLI

**Files:**
- Create: `evals/multihop/prepare.py`
- Test: `tests/unit/evals/test_multihop_prepare.py`

**Interfaces:**
- Consumes: everything produced by Tasks 1 and 2, exactly as named there.
- Produces:
  - `build(dataset: str, size: str, *, seed: int = 7, public_share: float = 0.4, raw_dir: Path = Path(".data/multihop/raw"), out_root: Path = Path(".data/multihop")) -> Path` returns `out_root / f"{dataset}-{size}"`, which holds `corpus/<audience>/<passage-id>.md`, `golden.jsonl`, `seed.sh`, `meta.json`.
  - `main(argv: list[str] | None = None) -> None`, run as `python3 -m evals.multihop.prepare <dataset> --size smoke`. `--inspect` prints record counts and field names and exits.
  - `meta.json` keys: `dataset`, `size`, `seed`, `public_share`, `questions_used`, `questions_dropped`, `passages`, `cases`, `audiences` (audience to count).

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/evals/test_multihop_prepare.py`:

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/evals/test_multihop_prepare.py -q`
Expected: collection error, `ImportError: cannot import name 'prepare' from 'evals.multihop'`.

- [ ] **Step 3: Write the implementation**

Create `evals/multihop/prepare.py`:

```python
"""Build a benchmark folder: corpus by audience, golden set, seed script.

    python3 -m evals.multihop.prepare musique --size smoke      # -> .data/multihop/musique-smoke/

Run from the repository root. Needs no packages beyond the standard library.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import acl, sources


def _seed_script(out: Path, tenant: str) -> str:
    corpus = (out / "corpus").resolve()
    lines = [
        "#!/usr/bin/env bash",
        "# Run from the repository root. Creates the users, then ingests each audience folder.",
        "set -euo pipefail",
        'R="uv run ragstack"',
        f"T={tenant}",
        '$R user all-access --tenant "$T" ' + " ".join(f"--group {g}" for g in acl.GROUPS),
    ]
    lines += [f'$R user user-{g} --tenant "$T" --group {g}' for g in acl.GROUPS]
    lines.append('$R user user-public --tenant "$T"')

    def ingest(audience: str, grant: str) -> str:
        folder = shlex.quote(str(corpus / audience))
        return f"find {folder} -name '*.md' -print0 | xargs -0 -r -n 500 $R ingest --tenant \"$T\" {grant} > /dev/null"

    lines.append(ingest(acl.EVERYONE, "--everyone"))
    lines += [ingest(g, f"--group {g}") for g in acl.GROUPS]
    return "\n".join(lines) + "\n"


def build(
    dataset: str,
    size: str,
    *,
    seed: int = 7,
    public_share: float = 0.4,
    raw_dir: Path = Path(".data/multihop/raw"),
    out_root: Path = Path(".data/multihop"),
) -> Path:
    questions, passages = sources.load(dataset, raw_dir)
    tenant = f"mh-{dataset}"
    by_title: dict[str, list[str]] = defaultdict(list)
    for p in passages:
        by_title[p.title].append(p.id)

    keep = set(acl.pick_questions([q.id for q in questions], size, seed))
    usable = []
    dropped = 0
    for q in questions:
        if q.id not in keep:
            continue
        if not q.support_titles or any(t not in by_title for t in q.support_titles):
            dropped += 1  # a supporting passage is missing from the corpus: cannot be scored
            continue
        usable.append((q, [pid for t in q.support_titles for pid in by_title[t]]))

    if size == "full":
        corpus = passages
    else:
        wanted = {t for q, _ in usable for t in (*q.context_titles, *q.support_titles)}
        corpus = [p for p in passages if p.title in wanted]
    audiences = {p.id: acl.audience(p.id, seed, public_share) for p in corpus}

    out = out_root / f"{dataset}-{size}"
    if out.exists():
        shutil.rmtree(out)
    for p in corpus:
        folder = out / "corpus" / audiences[p.id]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{p.id}.md").write_text(f"# {p.title}\n\n{p.text}\n", encoding="utf-8")

    cases: list[dict[str, object]] = []
    for q, support in usable:
        cases += acl.make_cases(
            dataset=dataset,
            tenant=tenant,
            question_id=q.id,
            question=q.text,
            answers=q.answers,
            support_ids=support,
            audiences=audiences,
            user=acl.restricted_user(q.id, seed),
        )
    (out / "golden.jsonl").write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")
    (out / "seed.sh").write_text(_seed_script(out, tenant), encoding="utf-8")
    meta = {
        "dataset": dataset,
        "size": size,
        "seed": seed,
        "public_share": public_share,
        "questions_used": len(usable),
        "questions_dropped": dropped,
        "passages": len(corpus),
        "cases": len(cases),
        "audiences": dict(Counter(audiences.values())),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"{dataset}-{size}: {len(usable)} questions ({dropped} dropped), {len(corpus)} passages, "
        f"{len(cases)} cases -> {out}"
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sources.DATASETS)
    ap.add_argument("--size", choices=sorted(acl.SIZES), default="sample")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--public-share", type=float, default=0.4)
    ap.add_argument("--raw-dir", type=Path, default=Path(".data/multihop/raw"))
    ap.add_argument("--out", type=Path, default=Path(".data/multihop"))
    ap.add_argument("--inspect", action="store_true", help="print record counts and field names, then exit")
    args = ap.parse_args(argv)
    if args.inspect:
        print(sources.inspect(args.dataset, args.raw_dir))
        return
    build(
        args.dataset,
        args.size,
        seed=args.seed,
        public_share=args.public_share,
        raw_dir=args.raw_dir,
        out_root=args.out,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/unit/evals -q`
Expected: `27 passed` (11 + 10 + 6).

- [ ] **Step 5: Lint**

Run: `uv run ruff check tests/unit/evals && uv run ruff format --check tests/unit/evals`
Expected: all checks passed. If the format check fails, run `uv run ruff format tests/unit/evals` and re-run Step 4.

- [ ] **Step 6: Commit**

```bash
git add evals/multihop/prepare.py tests/unit/evals/test_multihop_prepare.py
git commit -m "feat(evals): build corpus-by-audience, golden set and seed script per dataset"
```

---

### Task 4: Check the real data (needs network)

This task downloads about 65 MB (the five datasets and their corpora). **Ask the user before running the downloads.** Nothing here is committed unless a fix is needed.

**Files:**
- Modify (only if a real shape differs): `evals/multihop/sources.py`, `tests/unit/evals/test_multihop_sources.py`

- [ ] **Step 1: Confirm the download with the user, then inspect all five datasets**

Run:
```bash
for d in musique 2wiki hotpotqa nq popqa; do python3 -m evals.multihop.prepare $d --inspect; done
```
Expected: for each dataset two lines, for example `hotpotqa: <n> question records, fields [...]` and `hotpotqa: <n> corpus records, fields [...]`. The question counts are not verified yet; expect around 1,000 per dataset, and report the real numbers. Write the real counts and field lists into the Task 4 notes in the final summary.
If a download fails with `Git LFS pointer`, the `resolve/` URL did not return data: stop and report it to the user.

- [ ] **Step 2: Build every dataset at smoke size**

Run:
```bash
for d in musique 2wiki hotpotqa nq popqa; do python3 -m evals.multihop.prepare $d --size smoke; done
```
Expected: one summary line each, such as `hotpotqa-smoke: 50 questions (0 dropped), <n> passages, 100 cases -> .data/multihop/hotpotqa-smoke`.
If MuSiQue raises `ValueError: cannot find supporting passages; record fields: [...]`, its QA file has a different shape from the one assumed. Read the field list from Step 1, then change `_support_titles`, `_answers` and `_context_titles` in `evals/multihop/sources.py` to read the real fields, and add a test record with that exact shape to `tests/unit/evals/test_multihop_sources.py` before changing the code.

- [ ] **Step 3: Check how many questions were dropped and why**

Run: `for d in musique 2wiki hotpotqa nq popqa; do python3 -c "import json;m=json.load(open('.data/multihop/$d-smoke/meta.json'));print('$d',m['questions_used'],'used',m['questions_dropped'],'dropped',m['passages'],'passages')"; done`
Expected: dropped is 0 or small. If more than 10% of a dataset's questions are dropped, support titles are not matching corpus titles. Print five dropped questions' `support_titles` against a few corpus titles for that dataset, find the cause (for example a title that has extra whitespace or a different case), fix the matching in `evals/multihop/prepare.py` with a test, and re-run this step. Report the dropped share per dataset to the user either way.

- [ ] **Step 4: Check the golden file and the seed script on one dataset**

Run:
```bash
head -c 700 .data/multihop/hotpotqa-smoke/golden.jsonl
bash -n .data/multihop/hotpotqa-smoke/seed.sh && echo "seed.sh syntax ok"
ls .data/multihop/hotpotqa-smoke/corpus
```
Expected: the first lines show a baseline case for `all-access` followed by a restricted case; `seed.sh syntax ok`; corpus folders among `everyone g1 g2 g3 g4`.

- [ ] **Step 5: Commit only if Step 2 or 3 needed a code change**

```bash
git add evals/multihop tests/unit/evals
git commit -m "fix(evals): match the real shape of the HippoRAG 2 dataset files"
```
If no code changed, skip the commit.

---

### Task 5: Optional indexing cost and time in the eval report

**Files:**
- Create: `src/ragstack/application/evaluation/index_stats.py`
- Modify: `src/ragstack/application/evaluation/runner.py` (the `run` signature and just before `run = EvalRun(...)`)
- Modify: `src/ragstack/application/evaluation/report.py` (`_COLUMNS` and `_fmt`)
- Modify: `src/ragstack/interfaces/cli/commands/evaluate.py` (new option, pass-through)
- Test: `tests/unit/application/test_index_stats.py`

**Interfaces:**
- Produces:
  - `INDEX_KEYS: tuple[str, ...]` = `("index_cost_usd", "index_seconds", "index_tokens_in", "index_tokens_out")`
  - `load_index_stats(path: Path) -> dict[str, float]` (raises `ValueError` on unknown keys, negative or non-numeric values)
  - `merge_index_stats(metrics: dict[str, float], stats: dict[str, float] | None) -> None`
  - `EvalRunner.run(self, name, config, cases, index_stats: dict[str, float] | None = None) -> EvalRun`
  - CLI: `ragstack eval GOLDEN --index-stats stats.json`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/application/test_index_stats.py`:

```python
import json

import pytest

from ragstack.application.evaluation import comparison_table
from ragstack.application.evaluation.index_stats import INDEX_KEYS, load_index_stats, merge_index_stats
from ragstack.domain.models import EvalRun


def _write(tmp_path, data):
    p = tmp_path / "stats.json"
    p.write_text(json.dumps(data))
    return p


def test_load_valid_stats(tmp_path):
    stats = load_index_stats(
        _write(tmp_path, {"index_cost_usd": 1.5, "index_seconds": 90, "index_tokens_in": 1000})
    )
    assert stats == {"index_cost_usd": 1.5, "index_seconds": 90.0, "index_tokens_in": 1000.0}
    assert all(isinstance(v, float) for v in stats.values())


def test_load_rejects_unknown_key(tmp_path):
    with pytest.raises(ValueError, match="unknown index stat"):
        load_index_stats(_write(tmp_path, {"cost": 1}))


@pytest.mark.parametrize("bad", [-1, "3", True, None])
def test_load_rejects_bad_values(tmp_path, bad):
    with pytest.raises(ValueError, match="index_seconds"):
        load_index_stats(_write(tmp_path, {"index_seconds": bad}))


def test_merge_adds_stats_and_ignores_none():
    metrics = {"mrr": 0.5}
    merge_index_stats(metrics, None)
    assert metrics == {"mrr": 0.5}
    merge_index_stats(metrics, {"index_seconds": 12.0})
    assert metrics == {"mrr": 0.5, "index_seconds": 12.0}


def test_keys_are_the_documented_four():
    assert INDEX_KEYS == ("index_cost_usd", "index_seconds", "index_tokens_in", "index_tokens_out")


def test_report_shows_index_columns_only_when_present():
    plain = EvalRun(name="a", config={}, metrics={"mrr": 0.5, "cost_usd_per_query": 0.01})
    assert "index_" not in comparison_table([plain])
    graph = EvalRun(
        name="b",
        config={},
        metrics={"mrr": 0.6, "cost_usd_per_query": 0.02, "index_cost_usd": 1.5, "index_seconds": 90.0},
    )
    table = comparison_table([plain, graph])
    header, _, row_a, row_b = table.strip().splitlines()
    assert "index_cost_usd" in header and "index_seconds" in header
    assert row_a.rstrip().endswith("– | – |")  # no index stats for the plain run
    assert row_b.rstrip().endswith("$1.5000 | 90 |")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/application/test_index_stats.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'ragstack.application.evaluation.index_stats'`.

- [ ] **Step 3: Write the index stats module**

Create `src/ragstack/application/evaluation/index_stats.py`:

```python
"""Optional indexing cost and time, reported next to per-query cost and latency.

Graph methods pay LLM tokens and minutes when they index, so a query-only cost hides most of the
bill. Whatever builds an index writes one JSON file with these keys, and `ragstack eval` merges it.
"""

from __future__ import annotations

import json
from pathlib import Path

INDEX_KEYS = ("index_cost_usd", "index_seconds", "index_tokens_in", "index_tokens_out")


def load_index_stats(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    unknown = sorted(set(raw) - set(INDEX_KEYS))
    if unknown:
        raise ValueError(f"unknown index stat(s) {unknown}; allowed: {list(INDEX_KEYS)}")
    stats: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ValueError(f"{key} must be a number of at least 0, got {value!r}")
        stats[key] = float(value)
    return stats


def merge_index_stats(metrics: dict[str, float], stats: dict[str, float] | None) -> None:
    if stats:
        metrics.update(stats)
```

- [ ] **Step 4: Wire it into the runner**

In `src/ragstack/application/evaluation/runner.py`, add the import after the existing `.judge` import:

```python
from .index_stats import merge_index_stats
```

Change the `run` signature from
```python
    async def run(self, name: str, config: dict[str, Any], cases: list[EvalCase]) -> EvalRun:
```
to
```python
    async def run(
        self,
        name: str,
        config: dict[str, Any],
        cases: list[EvalCase],
        index_stats: dict[str, float] | None = None,
    ) -> EvalRun:
```

Replace the line `        metrics["cases"] = float(len(rows))` with:
```python
        metrics["cases"] = float(len(rows))
        merge_index_stats(metrics, index_stats)
```

- [ ] **Step 5: Show the columns in the report**

In `src/ragstack/application/evaluation/report.py`, change the end of `_COLUMNS` from
```python
    "latency_p50_ms",
    "cost_usd_per_query",
]
```
to
```python
    "latency_p50_ms",
    "cost_usd_per_query",
    "index_cost_usd",
    "index_seconds",
]
```
and replace the body of `_fmt` after the first `if` with:
```python
    if key.endswith("_ms") or key == "index_seconds":
        return f"{v:.0f}"
    if key.startswith("cost") or key == "index_cost_usd":
        return f"${v:.4f}"
    return f"{v:.3f}"
```

- [ ] **Step 6: Add the CLI option**

In `src/ragstack/interfaces/cli/commands/evaluate.py`, add the import below the existing `ragstack.application.evaluation` import:
```python
from ragstack.application.evaluation.index_stats import load_index_stats
```
Add this parameter after `fail_on_leak`:
```python
index_stats: Path | None = (
    typer.Option(
        None,
        exists=True,
        help="JSON with index_cost_usd, index_seconds, index_tokens_in, index_tokens_out; "
        "applies to every config in this run, so run once per index",
    ),
)
```
After the line `configs = [load_config(p) for p in config] or [load_config(None)]` add:
```python
    stats = load_index_stats(index_stats) if index_stats else None
```
and change the runner call to
```python
            run_ = await sub.eval_runner().run(cfg.name, cfg.model_dump(), cases, stats)
```

- [ ] **Step 7: Run the tests, lint and type check**

Run: `uv run pytest tests/unit -q && uv run ruff check . && uv run ruff format --check . && uv run mypy`
Expected: all unit tests pass (the new file adds 9 tests), ruff reports no problems, `Success: no issues found`. If ruff format fails on the new test file only, run `uv run ruff format tests/unit/application/test_index_stats.py` and repeat.

- [ ] **Step 8: Check the CLI help**

Run: `uv run ragstack eval --help | grep -A2 index-stats`
Expected: the `--index-stats` option and its help text appear.

- [ ] **Step 9: Commit**

```bash
git add src/ragstack/application/evaluation tests/unit/application/test_index_stats.py src/ragstack/interfaces/cli/commands/evaluate.py
git commit -m "feat(eval): report indexing cost and time next to query cost and latency"
```

---

### Task 6: Make targets and README

**Files:**
- Modify: `Makefile`
- Modify: `README.md` (insert a new `###` section before the line `## Status`)

**Interfaces:**
- Consumes: the CLI from Task 3 (`python3 -m evals.multihop.prepare <dataset> --size <size>`), the generated `seed.sh` and `golden.jsonl`, and the `--out` and `--config` options of `ragstack eval`.
- Produces: `make musique`, `make 2wiki`, `make hotpotqa`, `make nq`, `make popqa`, each taking `SIZE=full|sample|smoke` (default `sample`).

- [ ] **Step 1: Add the targets**

In `Makefile`, change line 1 from
```make
.PHONY: install lint fmt type test check db seed eval beir financebench run
```
to
```make
.PHONY: install lint fmt type test check db seed eval beir financebench musique 2wiki hotpotqa nq popqa run
```
Insert this block directly above the `run:` line. Recipe lines start with a TAB character:
```make
# Multi-hop and simple-QA benchmarks with a seeded ACL layer: make musique SIZE=smoke
# (needs real embeddings: RAGSTACK_EMBEDDER=fastembed RAGSTACK_RERANKER=fastembed)
SIZE ?= sample
MULTIHOP_CONFIGS = $(foreach c,$(wildcard evals/configs/*.yaml),--config $(c))
define MULTIHOP
$(1):
	python3 -m evals.multihop.prepare $(1) --size $(SIZE)
	bash .data/multihop/$(1)-$(SIZE)/seed.sh
	uv run ragstack eval .data/multihop/$(1)-$(SIZE)/golden.jsonl --out evals/runs-$(1)-$(SIZE) $(MULTIHOP_CONFIGS)
endef
$(foreach d,musique 2wiki hotpotqa nq popqa,$(eval $(call MULTIHOP,$(d))))
```

- [ ] **Step 2: Check the expansion without running anything**

Run: `make -n musique SIZE=smoke`
Expected, three lines (the third lists one `--config` per file in `evals/configs/`):
```
python3 -m evals.multihop.prepare musique --size smoke
bash .data/multihop/musique-smoke/seed.sh
uv run ragstack eval .data/multihop/musique-smoke/golden.jsonl --out evals/runs-musique-smoke --config evals/configs/agentic.yaml ...
```
Then run `make -n 2wiki | head -1`. Expected: `python3 -m evals.multihop.prepare 2wiki --size sample`.
If make reports `missing separator`, the recipe lines were saved with spaces: replace the leading spaces with one TAB.

- [ ] **Step 3: Add the README section**

In `README.md`, insert before the `## Status` heading (it follows the FinanceBench subsection):

````markdown
### Multi-hop and simple QA with permissions (MuSiQue, 2Wiki, HotpotQA, NQ, PopQA)

Five public QA sets, in the slices HippoRAG 2 reports on (its
[Hugging Face dataset](https://huggingface.co/datasets/osunlp/HippoRAG_2)). They test whether
retrieval can chain facts across passages, and, with the access layer below, what permissions do to
those chains. This section adds the data and the evals. It adds no graph retriever.

```bash
make hotpotqa SIZE=smoke      # 50 questions, quick check
make musique  SIZE=sample     # 200 questions (default)
make popqa    SIZE=full       # every question in the slice, the full corpus
```

`make 2wiki`, `make nq` and `make musique` work the same way. Each target downloads the data once
into `.data/multihop/raw`, builds `.data/multihop/<dataset>-<size>/`, seeds a tenant `mh-<dataset>`
and runs every config in `evals/configs`.

| size | questions | corpus | compare with the paper? |
|---|---|---|---|
| `full` | all in the slice | the full corpus | yes |
| `sample` | 200, chosen by the seed | passages of those questions | no, fewer distractors |
| `smoke` | 50, a subset of `sample` | passages of those questions | no, fewer distractors |

**Access layer.** These sets have no users, so a seed adds them. Each passage is one document and
goes to one of four groups (`g1` to `g4`) or to everyone (40% by default; `--public-share`). Each
question becomes two cases: one for `all-access`, who reads everything, and one for a seeded
restricted user (`user-g1` to `user-g4`, or `user-public`). If the restricted user cannot read every
supporting passage, the question cannot be answered for them, so the case expects a refusal and the
locked passages count toward the leak rate. A user in one group reads about 55% of passages, so most
restricted multi-hop cases are refusals by design. Cases carry tags `n_support=<k>` and
`n_locked=<k>` for splitting results.

**Indexing cost.** Per-query cost and latency are always reported. Methods that build an index with
an LLM can write a JSON file with `index_cost_usd`, `index_seconds`, `index_tokens_in` and
`index_tokens_out` and pass it with `ragstack eval --index-stats stats.json`. The table then shows
index cost and time as extra columns. Nothing in this repository writes that file yet.

**Not measured here yet:** token F1 and exact match (correctness uses the LLM judge), and any
result numbers. Check each source dataset's licence before redistributing data; nothing is
committed to this repository.
````
(The inner fenced block is part of the README text: the outer four-backtick fence is only for this plan.)

- [ ] **Step 4: Check the README renders and commands match**

Run: `grep -n "Multi-hop and simple QA" README.md && grep -n "^## Status" README.md`
Expected: the new heading's line number is smaller than the `## Status` line number.

- [ ] **Step 5: Commit**

```bash
git add Makefile README.md
git commit -m "docs(evals): make targets and README for the multi-hop benchmarks"
```

---

### Task 7: Amend the spec and run the full check

**Files:**
- Modify: `docs/superpowers/specs/2026-12-21-multihop-evals-design.md`

- [ ] **Step 1: Fix the two spec details that the plan made exact**

In the spec, replace the line
```
- Users: `all-access` (member of every group), `g1` to `g4` (one group each) and `public` (no groups).
```
with
```
- Users: `all-access` (member of every group), `user-g1` to `user-g4` (one group each) and `user-public` (no groups). Groups are `g1` to `g4`.
```
Replace the whole "Open items, to check while building" list's first item with
```
- Source: the Hugging Face dataset `osunlp/HippoRAG_2` (`resolve/` URLs, because `raw/` returns a Git LFS pointer for some files). NQ is the file `nq_rear`. Corpus files are `{title, text}` lists. Its licence is not stated on the dataset card. The MuSiQue question file's shape was not readable when the plan was written, so a task verifies it against the real file.
```

- [ ] **Step 2: Run the whole check**

Run: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest tests/unit -q`
Expected: no ruff problems, `Success: no issues found`, and all unit tests pass. Integration tests need Docker and are not part of this check.

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs/2026-12-21-multihop-evals-design.md
git commit -m "docs(evals): align the spec with the exact user ids and data source"
```

- [ ] **Step 4: Report**

Tell the user: what was added, the real counts and dropped shares from Task 4, which datasets (if any) needed a shape fix, and that no result numbers exist yet because no run was made against a real model.

---

## Self-review

**Spec coverage.** Datasets and sizes: Tasks 2 and 3 (`SIZES`, `pick_questions`, corpus rule). ACL layer, users, public share, per-audience folders and seed script: Tasks 1 and 3. Two golden cases and tags: Task 1 (`make_cases`). Cost and latency split: Task 5. Make targets and README: Task 6. Testing section (determinism, share tolerance, locked-support rule, baseline without forbidden passages, smoke end to end): Tasks 1, 3, 4. Open items: source, licence and MuSiQue shape in Task 4 and the spec edit in Task 7; ingest speed for 6,000 to 12,000 files is not tested by any task, because the full-size run needs real embeddings and money. The seed script batches 500 files per `ragstack ingest` call, and the user should time a `SIZE=sample` run first.

**Placeholders.** None. Task 4 has conditional fixes, but each one names the file, the function and the test to add first.

**Type consistency.** `make_cases` keyword names match between Task 1 and the call in Task 3. `Question` and `Passage` fields match between Tasks 2 and 3 (`support_titles`, `context_titles`). `build()` signature matches the tests. `run(..., index_stats)` matches the CLI call and the `merge_index_stats` signature.
