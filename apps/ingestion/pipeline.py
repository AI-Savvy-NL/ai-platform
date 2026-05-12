import uuid
from pathlib import Path

import structlog

from apps.ingestion.loaders.pdf_loader import load_pdf
from apps.ingestion.processors.cleaner import clean_text
from libs.embeddings import get_embedder
from libs.retrieval.chunking import chunk_text
from libs.retrieval.vector_store import VectorStore
from libs.utils.settings import get_settings

logger = structlog.get_logger(__name__)


async def ingest_pdf(path: str | Path) -> int:
    settings = get_settings()
    embedder = get_embedder(settings.embedding_model)
    store = VectorStore(
        url=settings.qdrant_url,
        collection=settings.qdrant_collection,
        dim=settings.embedding_dim,
        api_key=settings.qdrant_api_key or None,
    )
    await store.ensure_collection()

    pages = load_pdf(path)
    points: list[dict] = []

    for page in pages:
        cleaned = clean_text(page["text"])
        chunks = chunk_text(cleaned, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap, metadata=page["metadata"])
        texts = [c.text for c in chunks]
        vectors = embedder.embed(texts)

        for chunk, vector in zip(chunks, vectors):
            points.append({"id": str(uuid.uuid4()), "vector": vector, "text": chunk.text, "metadata": chunk.metadata})

    await store.upsert(points)
    logger.info("ingestion.complete", path=str(path), num_chunks=len(points))
    return len(points)
