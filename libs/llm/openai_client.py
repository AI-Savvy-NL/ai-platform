import time

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import BaseLLMClient, ChatMessage, ChatResponse


class OpenAIClient(BaseLLMClient):
    def __init__(self, model: str = "gpt-4o") -> None:
        self._client = AsyncOpenAI()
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
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.monotonic() - t0) * 1000
        choice = response.choices[0]
        return ChatResponse(
            content=choice.message.content or "",
            model=response.model,
            usage=dict(response.usage or {}),
            latency_ms=latency_ms,
        )
