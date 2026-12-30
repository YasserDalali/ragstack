"""LLM through the local Claude Code CLI (`claude -p`), so a Claude Code login is the only credential.
Tools, hooks, skills, MCP and saved sessions are off: it behaves as a plain text model. The CLI has no
max-tokens or temperature flag, so those arguments are ignored. Slower than an API call (1-2 s startup)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Awaitable, Callable

from ragstack.domain.ports.llm import ChatMessage, Completion

Runner = Callable[[list[str], str], Awaitable[tuple[int, str, str]]]  # argv, stdin -> code, stdout, stderr


_TIMEOUT_S = 300.0
_PLAIN = (
    "Follow the user's instructions exactly and reply with nothing else."  # not the coding agent's prompt
)


async def _subprocess(argv: list[str], stdin: str) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as empty:  # not the project, nor a shared folder: no CLAUDE.md to read
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=empty,
            )
        except FileNotFoundError as e:
            raise RuntimeError(
                f"{argv[0]!r} was not found: install Claude Code and sign in, or set RAGSTACK_CLAUDE_CODE_BIN"
            ) from e
        try:
            out, err = await asyncio.wait_for(proc.communicate(stdin.encode()), _TIMEOUT_S)
        finally:
            if proc.returncode is None:  # timed out or cancelled: do not leave it running
                proc.kill()
                await proc.wait()
    return proc.returncode or 0, out.decode(), err.decode()


def _transcript(messages: list[ChatMessage]) -> str:
    turns = [m for m in messages if m.role != "system"]
    if len(turns) == 1:
        return turns[0].content
    label = {"user": "User", "assistant": "Assistant"}
    return "\n\n".join(f"{label[m.role]}: {m.content}" for m in turns) + "\n\nAssistant:"


class ClaudeCodeLLM:
    def __init__(
        self,
        model: str = "claude-haiku-5-5",
        binary: str = "claude",
        concurrency: int = 4,
        runner: Runner = _subprocess,
    ) -> None:
        self.model = model
        self.binary = binary
        self.name = f"claude-code:{model}"
        self._run = runner
        self._slots = asyncio.Semaphore(concurrency)

    async def complete(
        self, messages: list[ChatMessage], max_tokens: int = 1024, temperature: float = 0.0
    ) -> Completion:
        system = "\n".join(m.content for m in messages if m.role == "system")
        argv = [
            self.binary, "-p", "--model", self.model, "--tools", "", "--no-session-persistence",
            "--disable-slash-commands", "--setting-sources", "", "--strict-mcp-config",
            "--output-format", "json", "--system-prompt", system or _PLAIN,
        ]  # fmt: skip
        async with self._slots:
            code, out, err = await self._run(argv, _transcript(messages))
        if code != 0:
            raise RuntimeError(f"claude exited {code}: {(err or out)[:300]}")
        data = json.loads(out)
        if data.get("is_error"):
            raise RuntimeError(f"claude error: {str(data.get('result'))[:300]}")
        usage = data.get("usage", {})
        return Completion(
            text=str(data.get("result", "")),
            model=self.model,
            input_tokens=sum(
                int(usage.get(k, 0))
                for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            ),
            output_tokens=int(usage.get("output_tokens", 0)),
            extra={"cost_usd": data.get("total_cost_usd", 0.0)},
        )
