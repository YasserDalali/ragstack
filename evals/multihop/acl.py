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
