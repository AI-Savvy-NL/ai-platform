import re
from dataclasses import dataclass


@dataclass
class PIIResult:
    found: bool
    types: list[str]


_PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b"),
    "phone_nl": re.compile(r"\b(?:\+31|0)[1-9]\d{8}\b"),
    "bsn": re.compile(r"\b\d{9}\b"),
    "iban": re.compile(r"\bNL\d{2}[A-Z]{4}\d{10}\b"),
}


def detect_pii(text: str) -> PIIResult:
    found_types = [name for name, pattern in _PII_PATTERNS.items() if pattern.search(text)]
    return PIIResult(found=bool(found_types), types=found_types)


def redact_pii(text: str) -> str:
    for name, pattern in _PII_PATTERNS.items():
        placeholder = f"[{name.upper()}_REDACTED]"
        text = pattern.sub(placeholder, text)
    return text
