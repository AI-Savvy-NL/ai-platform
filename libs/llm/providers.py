from enum import StrEnum
from functools import lru_cache

from .base import BaseLLMClient


class LLMProvider(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@lru_cache(maxsize=4)
def get_llm_client(provider: LLMProvider, model: str) -> BaseLLMClient:
    match provider:
        case LLMProvider.OPENAI:
            from .openai_client import OpenAIClient
            return OpenAIClient(model=model)
        case LLMProvider.ANTHROPIC:
            from .anthropic_client import AnthropicClient
            return AnthropicClient(model=model)
        case _:
            raise ValueError(f"Unknown provider: {provider}")
