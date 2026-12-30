"""Which LLM the lab uses, changeable at runtime. An API key lives in this process's memory only:
it is never written to disk, never logged and never sent back to the browser."""

from __future__ import annotations

import shutil
import time
from typing import Any

from ragstack.domain.ports import ChatMessage
from ragstack.infrastructure.di.container import Container

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
PROVIDERS = ("claude-code", "anthropic", "offline")
_DEPENDENTS = (
    "judge_llm",
    "index_llm",
    "graph_indexer",
    "index",
    "ingestion",
    "retrieval",
    "agent",
    "ask",
    "search",
)


class LlmChoice:
    def __init__(self, container: Container) -> None:
        self.c = container
        self.key_set = bool(container.settings.anthropic_api_key)

    def status(self) -> dict[str, Any]:
        s = self.c.settings
        kind, _, model = self.c.llm.name.partition(":")  # what really runs, whatever was asked for
        return {
            "provider": {"scripted": "offline"}.get(kind, kind if kind in PROVIDERS else "server"),
            "active": self.c.llm.name,
            "model": model if model in MODELS else MODELS[0],
            "models": MODELS,
            "claude_code_found": shutil.which(s.claude_code_bin) is not None,
            "has_key": self.key_set,
        }

    def apply(self, provider: str, model: str, api_key: str | None = None) -> None:
        if provider not in PROVIDERS:
            raise ValueError("provider must be claude-code, anthropic or offline")
        if model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}")
        s = self.c.settings
        if provider == "claude-code":
            from ragstack.infrastructure.llm.claude_code import ClaudeCodeLLM

            if shutil.which(s.claude_code_bin) is None:
                raise ValueError("The `claude` command was not found. Install Claude Code and sign in first.")
            llm: Any = ClaudeCodeLLM(model, s.claude_code_bin)
        elif provider == "anthropic":
            key = api_key or s.anthropic_api_key
            if not key:
                raise ValueError("Paste an Anthropic API key first.")
            try:
                from ragstack.infrastructure.llm.anthropic import AnthropicLLM
            except ImportError as e:
                raise ValueError("Install the extra first: pip install 'ragstack[anthropic]'") from e
            s.anthropic_api_key = key
            self.key_set = True
            llm = AnthropicLLM(key, model)
        else:
            from ragstack.infrastructure.llm.scripted import ScriptedLLM

            llm = ScriptedLLM()
        self.c.__dict__["llm"] = llm
        for name in _DEPENDENTS:
            self.c.__dict__.pop(name, None)

    async def test(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            reply = await self.c.llm.complete(
                [ChatMessage(role="user", content="Reply with the word OK.")], 16
            )
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        return {"ok": True, "ms": round((time.perf_counter() - t0) * 1000), "reply": reply.text.strip()[:60]}
