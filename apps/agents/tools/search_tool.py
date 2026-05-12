from dataclasses import dataclass

from libs.embeddings import get_embedder
from libs.retrieval.pipeline import RetrievalPipeline
from libs.retrieval.vector_store import VectorStore
from libs.utils.settings import get_settings


@dataclass
class SearchTool:
    name: str = "search_documents"
    description: str = "Search the document store for relevant information."

    async def run(self, query: str) -> str:
        settings = get_settings()
        embedder = get_embedder(settings.embedding_model)
        store = VectorStore(url=settings.qdrant_url, collection=settings.qdrant_collection, dim=settings.embedding_dim)
        pipeline = RetrievalPipeline(vector_store=store, embedder=embedder, top_k=5, reranker_top_k=3)
        result = await pipeline.retrieve(query)
        if not result.results:
            return "No relevant documents found."
        return "\n\n".join(f"[{i+1}] {r.text}" for i, r in enumerate(result.results))
