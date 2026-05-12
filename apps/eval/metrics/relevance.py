from libs.embeddings import get_embedder
import numpy as np


def answer_relevance_score(question: str, answer: str) -> float:
    """Cosine similarity between question and answer embeddings."""
    embedder = get_embedder()
    vecs = embedder.embed([question, answer])
    q, a = np.array(vecs[0]), np.array(vecs[1])
    return float(np.dot(q, a) / (np.linalg.norm(q) * np.linalg.norm(a) + 1e-8))
