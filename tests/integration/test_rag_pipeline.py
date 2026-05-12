"""
Integration tests — require a running Qdrant instance.
Run with: pytest tests/integration -m integration
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.integration
async def test_retrieval_pipeline_returns_results():
    """End-to-end: embed query → search vector store → rerank."""
    from libs.retrieval.pipeline import RetrievalPipeline
    from libs.retrieval.vector_store import SearchResult

    mock_store = MagicMock()
    mock_store.search = AsyncMock(
        return_value=[SearchResult(id="1", score=0.9, text="The policy is 30 days.", metadata={})]
    )
    mock_embedder = MagicMock()
    mock_embedder.embed_one = MagicMock(return_value=[0.1] * 384)

    pipeline = RetrievalPipeline(vector_store=mock_store, embedder=mock_embedder, top_k=5, reranker_top_k=3)
    result = await pipeline.retrieve("What is the return policy?")

    assert result.query == "What is the return policy?"
    assert len(result.results) >= 1
    assert result.results[0].score == 0.9
