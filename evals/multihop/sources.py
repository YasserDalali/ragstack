"""Download and parse the HippoRAG 2 slices of five QA datasets (standard library only).

Each dataset is two JSON files: the questions, and a corpus of `{title, text}` passages. MuSiQue, NQ
and PopQA questions carry the text of their supporting passages, and those are found by title and text,
as HippoRAG 2 does: several MuSiQue passages share one title. HotpotQA and 2Wiki name them by title only,
and there titles are unique.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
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
    support_passages: list[tuple[str, str]] = field(default_factory=list)  # (title, text), when known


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


def _support_passages(rec: dict[str, Any]) -> list[tuple[str, str]]:
    for key in ("paragraphs", "contexts"):
        if key in rec:
            found = [
                (p["title"], p.get("text", p.get("paragraph_text")))
                for p in rec[key]
                if p.get("is_supporting")
            ]
            return [] if any(text is None for _, text in found) else list(dict.fromkeys(found))
    return []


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
                support_passages=_support_passages(rec),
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
