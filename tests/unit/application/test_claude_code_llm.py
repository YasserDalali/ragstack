import asyncio
import json
import sys

import pytest

from ragstack.domain.ports import ChatMessage
from ragstack.infrastructure.llm.claude_code import ClaudeCodeLLM, _subprocess


def reply(result="ok", **over):
    body = {
        "result": result,
        "total_cost_usd": 0.001,
        "usage": {
            "input_tokens": 2,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 5,
            "output_tokens": 7,
        },
    }
    return json.dumps({**body, **over})


def fake(out, code=0, err=""):
    calls = []

    async def run(argv, stdin):
        calls.append((argv, stdin))
        return code, out, err

    return run, calls


async def test_one_shot_call_has_no_tools_and_returns_text_and_tokens():
    run, calls = fake(reply('{"a": 1}'))
    c = await ClaudeCodeLLM(runner=run).complete(
        [ChatMessage("system", "be brief"), ChatMessage("user", "hi")]
    )
    argv, stdin = calls[0]
    assert stdin == "hi"
    assert argv[argv.index("--system-prompt") + 1] == "be brief"
    assert argv[argv.index("--tools") + 1] == "" and "--no-session-persistence" in argv
    assert c.text == '{"a": 1}' and (c.input_tokens, c.output_tokens) == (17, 7)


async def test_few_shot_turns_become_a_transcript():
    run, calls = fake(reply())
    msgs = [ChatMessage("user", "q1"), ChatMessage("assistant", "a1"), ChatMessage("user", "q2")]
    await ClaudeCodeLLM(runner=run).complete(msgs)
    assert calls[0][1] == "User: q1\n\nAssistant: a1\n\nUser: q2\n\nAssistant:"
    argv = calls[0][0]
    assert "instructions" in argv[argv.index("--system-prompt") + 1]  # never the coding agent's own prompt


async def test_failures_raise_instead_of_returning_empty_text():
    with pytest.raises(RuntimeError, match="exited 1"):
        await ClaudeCodeLLM(runner=fake("", 1, "not logged in")[0]).complete([ChatMessage("user", "x")])
    with pytest.raises(RuntimeError, match="claude error"):
        await ClaudeCodeLLM(runner=fake(reply("boom", is_error=True))[0]).complete([ChatMessage("user", "x")])


async def test_the_process_runs_in_an_empty_folder_and_gets_the_prompt_on_stdin():
    script = "import os, sys; print(os.listdir()); print(sys.stdin.read())"
    assert await _subprocess([sys.executable, "-c", script], "hi") == (0, "[]\nhi\n", "")


async def test_a_cancelled_call_does_not_leave_the_process_running(tmp_path):
    alive = tmp_path / "alive"
    script = (
        f"import time; open({str(alive)!r}, 'w').close(); time.sleep(1); open({str(alive)!r}, 'w').write('x')"
    )
    call = asyncio.create_task(_subprocess([sys.executable, "-c", script], ""))
    while not alive.exists():
        await asyncio.sleep(0.01)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.sleep(1.2)
    assert alive.read_text() == ""


async def test_a_missing_binary_says_what_to_do():
    with pytest.raises(RuntimeError, match="install Claude Code"):
        await ClaudeCodeLLM(binary="no-such-claude").complete([ChatMessage("user", "x")])
