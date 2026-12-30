"""A step observer: (step name, payload) callbacks for tracing and live views. Nothing depends on one."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ragstack.domain.ports import Completion

Observer = Callable[[str, dict[str, Any]], None]


def usage(c: Completion) -> dict[str, Any]:
    return {
        "tokens_in": c.input_tokens,
        "tokens_out": c.output_tokens,
        "cost_usd": float(str(c.extra.get("cost_usd") or 0)),
    }
