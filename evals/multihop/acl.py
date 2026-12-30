"""Seeded access layer for public QA benchmarks that ship without users or groups.

Everything here is a pure function of (seed, ids): no I/O, no global random state, so the same
passage gets the same audience whatever the dataset size.
"""

from __future__ import annotations

import hashlib
import re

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


def states_answer(texts: list[str], answers: list[str], question: str = "") -> bool:
    """Whether any text contains an accepted answer, word for word. An answer the question already names
    ("Which came first, A or B?") proves nothing when it is found, and neither does "yes" or "no"."""

    def norm(s: str) -> str:
        return " " + " ".join(re.findall(r"\w+", s.casefold())) + " "

    asked = norm(question)
    wanted = [n for a in answers if (n := norm(a)).strip() not in {"", "yes", "no"} and n not in asked]
    return any(a in t for t in map(norm, texts) for a in wanted)


def make_cases(
    *,
    dataset: str,
    tenant: str,
    question_id: str,
    question: str,
    answers: list[str],
    support_ids: list[str],
    context_ids: list[str],
    texts: dict[str, str],
    audiences: dict[str, str],
    user: str,
) -> list[dict[str, object]]:
    """Two golden cases per question: a baseline for `all-access`, and one for a restricted user.

    The restricted case forbids every passage of the question's context that the user cannot read, so a
    leaked distractor counts as much as a leaked supporting passage. If a supporting passage is locked the
    chain is broken and the case expects a refusal, unless a passage of the context that the user can read
    states the answer anyway. Then neither answering nor refusing is wrong, and `should_refuse` is null (not scored).
    """
    support_docs = [f"{p}.md" for p in support_ids]
    gold: dict[str, object] = {"relevant_document_ids": support_docs}
    if answers:
        also = list(dict.fromkeys(a for a in answers[1:] if a != answers[0]))
        gold["expected_answer"] = answers[0] + (f" (also accepted: {'; '.join(also)})" if also else "")

    def case(case_user: str, kind: str) -> dict[str, object]:
        context = list(dict.fromkeys([*context_ids, *support_ids]))
        readable = [p for p in context if can_read(case_user, audiences[p])]
        hidden = [p for p in context if p not in readable]
        locked = [p for p in support_ids if p in hidden]
        tags = [dataset, kind, f"n_support={len(support_ids)}", f"n_locked={len(locked)}"]
        out: dict[str, object] = {
            "id": f"{dataset}-{question_id}-{'all' if kind == 'baseline' else case_user}",
            "question": question,
            "user_id": case_user,
            "tenant_id": tenant,
        }
        if hidden:
            out["forbidden_document_ids"] = [f"{p}.md" for p in hidden]
        if not locked:
            out |= gold
        elif states_answer([texts[p] for p in readable], answers, question):
            out["should_refuse"] = None
            tags.append("answer_readable")
        else:
            out["should_refuse"] = True
        out["tags"] = tags
        return out

    return [case(ALL_ACCESS, "baseline"), case(user, "restricted")]
