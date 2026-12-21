from __future__ import annotations

from ragstack.domain.ports.llm import ChatMessage, Completion


class GoogleAiLLM:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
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
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        )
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
