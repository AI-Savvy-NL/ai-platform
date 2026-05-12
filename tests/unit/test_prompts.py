import pytest
from libs.prompts.registry import load_prompt


def test_load_rag_prompt():
    prompt = load_prompt("rag", "answer_with_citations")
    assert "{context}" in prompt
    assert "{question}" in prompt


def test_load_refine_prompt():
    prompt = load_prompt("rag", "refine")
    assert "{existing_answer}" in prompt


def test_missing_prompt_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("rag", "nonexistent_prompt")
