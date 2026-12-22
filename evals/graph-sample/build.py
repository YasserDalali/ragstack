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
# What the lab suggests. `goal` says what the question demonstrates, `as` is the user it is asked as,
# `for` limits it to one method. "Which ship is DD-567?" relies on the USS Watts page being one of the
# seeded distractors: check it is still in the corpus after a rebuild.
SUGGESTIONS = [
    {"goal": "permission", "as": "user-public", "text": "What county is Erik Hort's birthplace a part of?",
     "note": "The facts exist, but Erik Hort's page is in group g3. A public user cannot read it, so the answer is declined."},
    {"goal": "insufficient", "as": "all-access", "text": "What is Marilou Berry's date of birth?",
     "note": "The user may read every page, but no page states it. The answer is declined for lack of evidence."},
    {"goal": "correct", "as": "all-access", "text": "Where was Erik Hort born?",
     "note": "One page states it: Montebello, New York. A cited answer."},
    {"goal": "usecase", "for": ["graph"], "as": "all-access",
     "text": "Who is the child of the first person who gave in person state of the union?",
     "note": "Three hops: State of the Union, Woodrow Wilson, Jessie Woodrow Wilson Sayre. The graph walk connects pages that share no words."},
    {"goal": "usecase", "for": ["hybrid"], "as": "user-public", "text": "Which ship is DD-567?",
     "note": "A rare token. Keyword search finds the page by its exact code, where meaning alone would blur it."},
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
    for text in QUESTIONS:
        mine = [c for c in cases if c["question"] == text]
        base = next(c for c in mine if c["user_id"] == "all-access")
        for d in base["relevant_document_ids"]:
            picked[d] = audience[d]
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
        "questions": SUGGESTIONS,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(docs)} passages, {len(SUGGESTIONS)} questions")


if __name__ == "__main__":
    main()
