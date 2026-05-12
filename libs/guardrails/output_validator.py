from dataclasses import dataclass


@dataclass
class ValidationResult:
    valid: bool
    reason: str | None = None


def validate_rag_output(answer: str, context_texts: list[str]) -> ValidationResult:
    if not answer.strip():
        return ValidationResult(valid=False, reason="empty_response")

    if len(answer) > 8000:
        return ValidationResult(valid=False, reason="response_too_long")

    # Minimal hallucination guard: flag if model claims certainty but context is empty
    if not context_texts and any(
        phrase in answer.lower() for phrase in ["according to", "the document states", "as mentioned"]
    ):
        return ValidationResult(valid=False, reason="unsupported_citation")

    return ValidationResult(valid=True)
