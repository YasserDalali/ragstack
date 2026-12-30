"""The Gemini adapter against a stubbed client: no network, no key."""

import logging
from types import SimpleNamespace

import pytest

from ragstack.domain.ports import ChatMessage
from ragstack.infrastructure.llm.google import GoogleAiLLM

pytest.importorskip("google.genai")


def reply(text, finish="STOP", thoughts=0):
    return SimpleNamespace(
        text=text,
        model_version="gemini-x-001",
        candidates=[SimpleNamespace(finish_reason=finish)],
        prompt_feedback=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=2, thoughts_token_count=thoughts
        ),
    )


def stubbed(answer):
    llm = GoogleAiLLM("no-key", "gemini-x")
    calls = []

    async def generate_content(**kwargs):
        calls.append(kwargs)
        return answer

    llm._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    )
    return llm, calls


async def test_roles_system_prompt_and_usage():
    llm, calls = stubbed(reply("score: 1", thoughts=30))
    out = await llm.complete(
        [ChatMessage("system", "be brief"), ChatMessage("user", "q"), ChatMessage("assistant", "a")]
    )
    (call,) = calls
    assert call["config"].system_instruction == "be brief"
    assert [c.role for c in call["contents"]] == ["user", "model"]
    assert (out.text, out.model) == ("score: 1", "gemini-x-001")
    assert (out.input_tokens, out.output_tokens) == (10, 32)  # thinking is billed as output


async def test_a_small_reply_budget_leaves_room_to_think():
    llm, calls = stubbed(reply("score: 1"))
    await llm.complete([ChatMessage("user", "q")], max_tokens=80)  # what the evidence grader asks for
    assert calls[0]["config"].max_output_tokens >= 80 + 1024


async def test_an_empty_reply_is_logged_with_its_reason(caplog):
    llm, _ = stubbed(reply(None, finish="MAX_TOKENS", thoughts=80))
    with caplog.at_level(logging.WARNING):
        out = await llm.complete([ChatMessage("user", "q")])
    assert out.text == "" and "MAX_TOKENS" in caplog.text


def test_transient_errors_are_retried():
    options = GoogleAiLLM("no-key")._client._api_client._http_options
    assert options.retry_options.attempts == 3
