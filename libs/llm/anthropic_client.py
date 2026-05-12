import time

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseLLMClient, ChatMessage, ChatResponse


class AnthropicClient(BaseLLMClient):
    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        self._client = anthropic.AsyncAnthropic()
        self._model = model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        t0 = time.monotonic()
        system = next((m.content for m in messages if m.role == "system"), None)
        user_messages = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        response = await self._client.messages.create(
            model=self._model,
            system=system or anthropic.NOT_GIVEN,
            messages=user_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.monotonic() - t0) * 1000
        content = response.content[0].text if response.content else ""
        return ChatResponse(
            content=content,
            model=response.model,
            usage={"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens},
            latency_ms=latency_ms,
        )
