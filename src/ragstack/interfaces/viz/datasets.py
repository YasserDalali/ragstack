"""Datasets a project can start from: the bundled sample and the smoke sets the evals prepared."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

from .sample import Sample, SampleDoc, SampleUser, load_sample

BUNDLED = "graph-sample"
SMOKE = {
    "musique-smoke": ("MuSiQue", "2 to 4 hop questions over Wikipedia paragraphs"),
    "2wiki-smoke": ("2WikiMultiHopQA", "Comparison and inference questions"),
    "hotpotqa-smoke": ("HotpotQA", "Two-paragraph bridge and comparison questions"),
    "nq-smoke": ("Natural Questions", "Single-hop questions from real search queries"),
    "popqa-smoke": ("PopQA", "Questions about long-tail entities"),
}
GROUPS = ("g1", "g2", "g3", "g4")
USERS = [SampleUser("all-access", GROUPS, "all-access")] + [
    SampleUser(f"user-{g}", (g,), f"user-{g}") for g in GROUPS
]
USERS.append(SampleUser("user-public", (), "user-public"))
EXTRA = 12  # distractor passages added next to the ones the questions need
QUESTIONS = 4


def catalog(bundled: Path) -> list[dict[str, Any]]:
    out = [
        {
            "id": BUNDLED,
            "title": "Multi-hop sample",
            "blurb": "23 Wikipedia pages in four access groups, with questions for every case",
            "documents": len(load_sample(bundled).docs),
            "method": "graph",
        }
    ]
    for key, (title, blurb) in SMOKE.items():
        if (_root(bundled) / key / "golden.jsonl").exists():
            out.append(
                {
                    "id": key,
                    "title": title,
                    "blurb": blurb,
                    "documents": QUESTIONS * 3 + EXTRA,
                    "method": "hybrid",
                }
            )
    return out


def _root(bundled: Path) -> Path:
    return bundled.parent.parent / ".data" / "multihop"


def build(bundled: Path, dataset: str) -> Sample:
    if dataset == BUNDLED:
        return load_sample(bundled)
    if dataset not in SMOKE or not (_root(bundled) / dataset / "golden.jsonl").exists():
        raise ValueError(f"unknown dataset {dataset}")
    return _smoke(_root(bundled) / dataset)


def _smoke(base: Path) -> Sample:
    cases = [json.loads(line) for line in (base / "golden.jsonl").read_text().splitlines()]
    audience = {f.name: a.name for a in (base / "corpus").iterdir() for f in a.iterdir()}
    baseline = [c for c in cases if c["user_id"] == "all-access"][:QUESTIONS]
    chosen = {d for c in baseline for d in c["relevant_document_ids"]}
    pool = sorted(set(audience) - chosen)
    chosen |= set(random.Random(7).sample(pool, min(EXTRA, len(pool))))
    docs = []
    for name in sorted(chosen):
        aud = audience[name]
        text = (base / "corpus" / aud / name).read_text(errors="ignore")
        docs.append(
            SampleDoc(
                path=base / "corpus" / aud / name,
                name=name,
                text=text,
                everyone=aud == "everyone",
                groups=() if aud == "everyone" else (aud,),
            )
        )
    asked = {c["question"] for c in baseline}
    locked = next((c for c in cases if c.get("should_refuse") and c["question"] in asked), None)
    questions = [
        {
            "goal": "correct",
            "as": "all-access",
            "text": c["question"],
            "note": f"The answer is {c['expected_answer']}.",
        }
        for c in baseline[:2]
    ]
    if locked:
        questions.insert(
            0,
            {
                "goal": "permission",
                "as": locked["user_id"],
                "text": locked["question"],
                "note": f"{locked['user_id']} cannot read a passage the answer needs, so it is declined.",
            },
        )
    return Sample("dataset", USERS, docs, questions)


def mixed_acl(base: Sample, tenant: str) -> Sample:
    """The same pages with every kind of grant: group, two groups, one user, everyone, and nobody.

    Pages the suggested questions depend on keep their rule, so each question still shows what it says."""
    by_group: dict[str, list[SampleDoc]] = {}
    for doc in sorted(base.docs, key=lambda x: x.name):
        if len(doc.groups) == 1 and not doc.everyone:
            by_group.setdefault(doc.groups[0], []).append(doc)
    swap: dict[str, dict[str, Any]] = {}
    if len(by_group.get("g1", [])) >= 3:
        swap[by_group["g1"][1].name] = {"groups": (), "users": ("user-direct",)}  # one named person
        swap[by_group["g1"][2].name] = {"groups": ("g1", "g2")}  # two groups
    if len(by_group.get("g2", [])) >= 4:
        swap[by_group["g2"][1].name] = {"groups": ("g2", "g3")}
        swap[by_group["g2"][3].name] = {"groups": (), "users": ()}  # nobody may read it
    docs = [replace(doc, **swap[doc.name]) if doc.name in swap else doc for doc in base.docs]
    users = [
        *base.users,
        SampleUser("user-direct", (), "user-direct"),
        SampleUser("user-g2g3", ("g2", "g3"), "user-g2g3"),
    ]
    return replace(base, tenant=tenant, docs=docs, users=users)
