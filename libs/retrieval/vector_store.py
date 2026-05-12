from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


@dataclass
class SearchResult:
    id: str
    score: float
    text: str
    metadata: dict


class VectorStore:
    def __init__(self, url: str, collection: str, dim: int, api_key: str | None = None) -> None:
        self._client = AsyncQdrantClient(url=url, api_key=api_key)
        self._collection = collection
        self._dim = dim

    async def ensure_collection(self) -> None:
        existing = [c.name for c in (await self._client.get_collections()).collections]
        if self._collection not in existing:
            await self._client.create_collection(
                self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )

    async def upsert(self, points: list[dict]) -> None:
        """points: list of {id, vector, text, metadata}"""
        await self._client.upsert(
            collection_name=self._collection,
            points=[
                PointStruct(
                    id=p["id"],
                    vector=p["vector"],
                    payload={"text": p["text"], **p.get("metadata", {})},
                )
                for p in points
            ],
        )

    async def search(self, vector: list[float], top_k: int = 10) -> list[SearchResult]:
        hits = await self._client.query_points(
            collection_name=self._collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchResult(
                id=str(h.id),
                score=h.score,
                text=h.payload.get("text", "") if h.payload else "",
                metadata={k: v for k, v in (h.payload or {}).items() if k != "text"},
            )
            for h in hits.points
        ]
