from fastapi import APIRouter, HTTPException

from apps.api.schemas.search import SearchRequest, SearchResponse, SearchResult
from libs.embeddings import get_embedder
from libs.retrieval.pipeline import RetrievalPipeline
from libs.retrieval.vector_store import VectorStore
from libs.utils.settings import get_settings

router = APIRouter()


@router.post("/", response_model=SearchResponse)
async def search(request: SearchRequest) -> SearchResponse:
    settings = get_settings()
    embedder = get_embedder(settings.embedding_model)
    store = VectorStore(
        url=settings.qdrant_url,
        collection=settings.qdrant_collection,
        dim=settings.embedding_dim,
    )
    pipeline = RetrievalPipeline(vector_store=store, embedder=embedder, top_k=request.top_k)
    try:
        result = await pipeline.retrieve(request.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SearchResponse(
        results=[SearchResult(id=r.id, score=r.score, text=r.text, metadata=r.metadata) for r in result.results],
        query=result.query,
        reranked=result.reranked,
    )
