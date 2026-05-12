import re

PROMPT_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (your|the) (system |)prompt",
    r"you are now",
    r"jailbreak",
    r"act as (if you are|a )",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS]


def detect_prompt_injection(text: str) -> bool:
    return any(p.search(text) for p in _COMPILED)


def sanitize_input(text: str, max_length: int = 4096) -> str:
    text = text.strip()[:max_length]
    return text
