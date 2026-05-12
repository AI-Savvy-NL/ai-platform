from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    metadata: dict
    index: int


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Split text into overlapping chunks by token-approximate character count."""
    words = text.split()
    chunks: list[Chunk] = []
    step = max(1, chunk_size - chunk_overlap)

    for i, start in enumerate(range(0, len(words), step)):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            break
        chunks.append(Chunk(text=" ".join(chunk_words), metadata=metadata or {}, index=i))

    return chunks
