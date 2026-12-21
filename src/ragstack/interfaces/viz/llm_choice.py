"""Which LLM the lab uses, changeable at runtime. An API key lives in this process's memory only:
it is never written to disk, never logged and never sent back to the browser."""

from __future__ import annotations

import shutil
import time
from typing import Any

from ragstack.domain.ports import ChatMessage
from ragstack.infrastructure.di.container import Container

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
_DEPENDENTS = ("judge_llm", "index", "ingestion", "retrieval", "agent", "ask", "search")


class LlmChoice:
    def __init__(self, container: Container) -> None:
        self.c = container
        self.provider = container.settings.llm
        self.model = container.settings.claude_code_model
        self.key_set = bool(container.settings.anthropic_api_key)

    def status(self) -> dict[str, Any]:
        s = self.c.settings
        return {
            "provider": self.provider if self.provider in {"claude-code", "anthropic"} else "offline",
            "model": self.model,
            "models": MODELS,
            "claude_code_found": shutil.which(s.claude_code_bin) is not None,
            "has_key": self.key_set,
        }

    def apply(self, provider: str, model: str, api_key: str | None = None) -> None:
        if provider not in {"claude-code", "anthropic", "offline"}:
            raise ValueError("provider must be claude-code, anthropic or offline")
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
        self.provider, self.model = provider, model

    async def test(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            reply = await self.c.llm.complete(
                [ChatMessage(role="user", content="Reply with the word OK.")], 16
            )
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        return {"ok": True, "ms": round((time.perf_counter() - t0) * 1000), "reply": reply.text.strip()[:60]}
