"""Rank metrics over ids. `retrieved` is ordered; `relevant` is a set. All in [0,1]."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_PUNCT = re.compile(r"[^\w\s]")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def _normalise(text: str) -> str:
    """SQuAD's answer normalisation: lower case, no punctuation, no articles, single spaces."""
    return " ".join(_ARTICLES.sub(" ", _PUNCT.sub(" ", text.lower())).split())


def exact_match(answer: str, reference: str) -> float:
    return float(_normalise(answer) == _normalise(reference))


def token_f1(answer: str, reference: str) -> float:
    """Overlap of the two token bags: 1 when they match, 0 when they share nothing."""
    got, want = _normalise(answer).split(), _normalise(reference).split()
    if not got or not want:
        return float("nan")
    overlap = sum((Counter(got) & Counter(want)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(got), overlap / len(want)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def mrr(retrieved: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        return float("nan")
    for i, rid in enumerate(retrieved, 1):
        if rid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    dcg = sum(1.0 / math.log2(i + 1) for i, rid in enumerate(retrieved[:k], 1) if rid in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0
