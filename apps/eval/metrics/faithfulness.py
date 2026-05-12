"""
Faithfulness: fraction of answer claims that are grounded in the retrieved context.
Uses LLM-as-judge for claim extraction + verification.
"""
import json

from libs.llm import LLMProvider, get_llm_client
from libs.llm.base import ChatMessage
from libs.utils.settings import get_settings

_EXTRACT_PROMPT = """Extract all factual claims from this answer as a JSON list of strings.
Answer: {answer}
JSON:"""

_VERIFY_PROMPT = """Given the context below, is the following claim supported?
Context: {context}
Claim: {claim}
Reply with JSON: {{"supported": true}} or {{"supported": false}}"""


async def faithfulness_score(answer: str, contexts: list[str]) -> float:
    settings = get_settings()
    llm = get_llm_client(LLMProvider(settings.default_llm_provider), settings.default_llm_model)
    context_text = "\n\n".join(contexts)

    extract_response = await llm.chat(
        [ChatMessage(role="user", content=_EXTRACT_PROMPT.format(answer=answer))],
        temperature=0.0,
    )
    try:
        claims: list[str] = json.loads(extract_response.content)
    except json.JSONDecodeError:
        return 0.0

    if not claims:
        return 1.0

    supported = 0
    for claim in claims:
        verify_response = await llm.chat(
            [ChatMessage(role="user", content=_VERIFY_PROMPT.format(context=context_text, claim=claim))],
            temperature=0.0,
        )
        try:
            result = json.loads(verify_response.content)
            if result.get("supported"):
                supported += 1
        except json.JSONDecodeError:
            pass

    return supported / len(claims)
