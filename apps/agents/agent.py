import json
import structlog

from libs.llm import LLMProvider, get_llm_client
from libs.llm.base import ChatMessage
from libs.utils.settings import get_settings
from .tools.search_tool import SearchTool

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are a research agent with access to a document search tool.
To search, respond with JSON: {"action": "search_documents", "query": "<your query>"}
When you have enough information, respond with: {"action": "final_answer", "answer": "<your answer>"}
Always base your answer on retrieved evidence."""


class ResearchAgent:
    def __init__(self, max_steps: int = 5) -> None:
        settings = get_settings()
        self._llm = get_llm_client(LLMProvider(settings.default_llm_provider), settings.default_llm_model)
        self._tools = {"search_documents": SearchTool()}
        self._max_steps = max_steps

    async def run(self, question: str) -> str:
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=question),
        ]

        for step in range(self._max_steps):
            response = await self._llm.chat(messages, temperature=0.0, max_tokens=512)
            content = response.content.strip()

            try:
                action = json.loads(content)
            except json.JSONDecodeError:
                logger.warning("agent.parse_error", step=step, content=content[:100])
                break

            if action.get("action") == "final_answer":
                logger.info("agent.done", steps=step + 1)
                return action.get("answer", "")

            tool_name = action.get("action")
            tool_query = action.get("query", "")
            tool = self._tools.get(tool_name)
            if not tool:
                break

            tool_result = await tool.run(tool_query)
            logger.info("agent.tool_call", tool=tool_name, step=step)

            messages.append(ChatMessage(role="assistant", content=content))
            messages.append(ChatMessage(role="user", content=f"Tool result:\n{tool_result}"))

        return "Agent could not produce a final answer within the step limit."
