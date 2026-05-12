import pytest
from libs.retrieval.chunking import chunk_text


def test_basic_chunking():
    text = " ".join([f"word{i}" for i in range(1000)])
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 100 for c in chunks)


def test_overlap():
    text = " ".join([f"word{i}" for i in range(200)])
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    # Last word of chunk N should appear near start of chunk N+1
    last_word = chunks[0].text.split()[-1]
    assert last_word in chunks[1].text


def test_empty_text():
    assert chunk_text("", chunk_size=100) == []


def test_single_chunk():
    text = "short text"
    chunks = chunk_text(text, chunk_size=512)
    assert len(chunks) == 1
    assert chunks[0].text == text
