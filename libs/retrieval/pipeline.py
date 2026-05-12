from dataclasses import dataclass

from .reranker import CrossEncoderReranker
from .vector_store import SearchResult, VectorStore
from libs.embeddings import Embedder


@dataclass
class RetrievalResult:
    results: list[SearchResult]
    query: str
    reranked: bool


class RetrievalPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        reranker: CrossEncoderReranker | None = None,
        top_k: int = 10,
        reranker_top_k: int = 3,
    ) -> None:
        self._store = vector_store
        self._embedder = embedder
        self._reranker = reranker
        self._top_k = top_k
        self._reranker_top_k = reranker_top_k

    async def retrieve(self, query: str) -> RetrievalResult:
        vector = self._embedder.embed_one(query)
        results = await self._store.search(vector, top_k=self._top_k)

        if self._reranker and results:
            results = self._reranker.rerank(query, results, top_k=self._reranker_top_k)
            return RetrievalResult(results=results, query=query, reranked=True)

        return RetrievalResult(results=results[: self._reranker_top_k], query=query, reranked=False)
