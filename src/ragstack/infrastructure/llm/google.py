from __future__ import annotations

import logging

from ragstack.domain.ports.llm import ChatMessage, Completion

log = logging.getLogger(__name__)

# Gemini counts its thinking tokens against max_output_tokens. Callers size max_tokens for the visible reply
# (80 for the grader, 64 for the judge), so without this room a thinking model stops before it writes a word.
# So max_tokens is not a hard cap here: a reply that rambles can run up to this much longer.
_THINKING_ROOM = 4096


class GoogleAiLLM:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        from google import genai
        from google.genai import types

        # This SDK never retries unless told to; three attempts is what the Anthropic and OpenAI SDKs do.
        retry = types.HttpRetryOptions(attempts=3)
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(retry_options=retry))
        self.model = model
        self.name = f"google:{model}"

    async def complete(
        self, messages: list[ChatMessage], max_tokens: int = 1024, temperature: float = 0.0
    ) -> Completion:
        from google.genai import types

        # Gemini takes the system prompt as config, and calls the assistant role "model".
        system = "\n".join(m.content for m in messages if m.role == "system")
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part.from_text(text=m.content)],
            )
            for m in messages
            if m.role != "system"
        ]
        resp = await self._client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system or None,
                max_output_tokens=max_tokens + _THINKING_ROOM,
                temperature=temperature,
            ),
        )
        if not resp.text:  # callers read an empty reply as "no evidence" or "no answer", so say why
            reason = resp.candidates[0].finish_reason if resp.candidates else resp.prompt_feedback
            log.warning("%s returned no text (%s)", self.name, reason)
        usage = resp.usage_metadata
        return Completion(
            text=resp.text or "",
            model=resp.model_version or self.model,
            input_tokens=(usage.prompt_token_count if usage else 0) or 0,
            # Gemini 2.5 "thinking" tokens are billed as output but reported separately.
            output_tokens=(
                ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0
            ),
        )
