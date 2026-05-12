import structlog

from apps.api.schemas.chat import ChatRequest, ChatResponse, Citation
from libs.embeddings import get_embedder
from libs.guardrails.input_filter import detect_prompt_injection, sanitize_input
from libs.guardrails.output_validator import validate_rag_output
from libs.llm import LLMProvider, get_llm_client
from libs.llm.base import ChatMessage
from libs.prompts.registry import load_prompt
from libs.retrieval.pipeline import RetrievalPipeline
from libs.retrieval.reranker import CrossEncoderReranker
from libs.retrieval.vector_store import VectorStore
from libs.utils.settings import get_settings

logger = structlog.get_logger(__name__)


def _build_context(results) -> tuple[str, list[Citation]]:
    citations: list[Citation] = []
    context_parts: list[str] = []
    for i, r in enumerate(results, start=1):
        context_parts.append(f"[{i}] {r.text}")
        citations.append(Citation(index=i, text=r.text[:200], source=r.metadata.get("source", "unknown")))
    return "\n\n".join(context_parts), citations


class RAGService:
    def __init__(self) -> None:
        settings = get_settings()
        embedder = get_embedder(settings.embedding_model)
        store = VectorStore(
            url=settings.qdrant_url,
            collection=settings.qdrant_collection,
            dim=settings.embedding_dim,
            api_key=settings.qdrant_api_key or None,
        )
        reranker = CrossEncoderReranker()
        self._pipeline = RetrievalPipeline(
            vector_store=store,
            embedder=embedder,
            reranker=reranker,
            top_k=settings.retrieval_top_k,
            reranker_top_k=settings.reranker_top_k,
        )
        self._llm = get_llm_client(
            LLMProvider(settings.default_llm_provider),
            settings.default_llm_model,
        )
        self._prompt_template = load_prompt("rag", "answer_with_citations")

    async def answer(self, request: ChatRequest) -> ChatResponse:
        question = sanitize_input(request.question)

        if detect_prompt_injection(question):
            logger.warning("guardrail.prompt_injection", question=question[:100])
            return ChatResponse(
                answer="I'm unable to process that request.",
                citations=[],
                model="guardrail",
                latency_ms=0.0,
            )

        retrieval = await self._pipeline.retrieve(question)
        context, citations = _build_context(retrieval.results)

        prompt = self._prompt_template.format(context=context, question=question)
        messages = [ChatMessage(role="user", content=prompt)]

        llm_response = await self._llm.chat(messages, temperature=0.0, max_tokens=1024)

        validation = validate_rag_output(llm_response.content, [r.text for r in retrieval.results])
        if not validation.valid:
            logger.warning("guardrail.output_invalid", reason=validation.reason)

        logger.info(
            "rag.answered",
            reranked=retrieval.reranked,
            num_sources=len(citations),
            latency_ms=llm_response.latency_ms,
        )

        return ChatResponse(
            answer=llm_response.content,
            citations=citations,
            model=llm_response.model,
            latency_ms=llm_response.latency_ms,
        )
