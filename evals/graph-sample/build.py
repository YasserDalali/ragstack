"""Build the lab sample from a real benchmark: MuSiQue, with the seeded ACL layer from `make musique`.

    uv run python evals/graph-sample/build.py            # needs .data/multihop/musique-smoke (make musique SIZE=smoke)

Picks a few multi-hop questions whose supporting passages sit in different audiences, adds distractor
passages, copies them to evals/graph-sample/corpus/<audience>/ and writes manifest.json. Deterministic."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT.parents[1] / ".data" / "multihop" / "musique-smoke"
QUESTIONS = [  # (question text, which user is locked out of a hop)
    "What county is Erik Hort's birthplace a part of?",
    "Who is the child of the Victim of Romance performer?",
    "When did the Battle at Choo Hoey's birthplace end?",
    "Who is the grandmother of Philippe, Duke of Orléans?",
    "Who is the child of the first person who gave in person state of the union?",  # 3 hops
]
DISTRACTORS = {"everyone": 5, "g1": 2, "g2": 2, "g3": 2, "g4": 1}  # passages per audience
USERS = {
    "all-access": ["g1", "g2", "g3", "g4"],
    "user-g1": ["g1"],
    "user-g2": ["g2"],
    "user-g3": ["g3"],
    "user-public": [],
}


def main() -> None:
    cases = [json.loads(line) for line in (SRC / "golden.jsonl").read_text().splitlines()]
    audience = {f.name: a.name for a in (SRC / "corpus").iterdir() for f in a.iterdir()}
    picked: dict[str, str] = {}  # passage file -> audience
    questions = []
    for text in QUESTIONS:
        mine = [c for c in cases if c["question"] == text]
        base = next(c for c in mine if c["user_id"] == "all-access")
        locked = next((c for c in mine if c.get("forbidden_document_ids")), None)
        for d in base["relevant_document_ids"]:
            picked[d] = audience[d]
        where = ", ".join(f"{d[:-3]} ({audience[d]})" for d in base["relevant_document_ids"])
        note = f"Answer: {base['expected_answer']}. Needs {where}."
        if locked:
            note += f" Locked for {locked['user_id']}."
        questions.append({"text": text, "note": note})
    rng = random.Random(7)
    for aud, n in DISTRACTORS.items():
        pool = sorted(f for f, a in audience.items() if a == aud and f not in picked)
        for f in rng.sample(pool, n):
            picked[f] = aud
    out = ROOT / "corpus"
    shutil.rmtree(out, ignore_errors=True)
    docs = []
    for f, aud in sorted(picked.items(), key=lambda kv: (kv[1], kv[0])):
        (out / aud).mkdir(parents=True, exist_ok=True)
        shutil.copy(SRC / "corpus" / aud / f, out / aud / f)
        docs.append({"file": f"corpus/{aud}/{f}", **({"everyone": True} if aud == "everyone" else {"groups": [aud]})})
    manifest = {
        "tenant": "graph-sample",
        "source": "MuSiQue (CC BY 4.0) with the seeded ACL layer of evals/multihop",
        "users": [{"id": u, "groups": g, "label": u} for u, g in USERS.items()],
        "docs": docs,
        "questions": questions,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(docs)} passages, {len(questions)} questions")


if __name__ == "__main__":
    main()
