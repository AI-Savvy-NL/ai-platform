from .vector_store import SearchResult


class CrossEncoderReranker:
    """Rerank using a cross-encoder model (sentence-transformers)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 3) -> list[SearchResult]:
        if not results:
            return []
        pairs = [(query, r.text) for r in results]
        scores: list[float] = self._model.predict(pairs).tolist()
        ranked = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
        return [r for _, r in ranked[:top_k]]
