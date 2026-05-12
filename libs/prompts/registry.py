from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent


def load_prompt(category: str, name: str) -> str:
    path = _PROMPTS_DIR / category / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {category}/{name}")
    return path.read_text(encoding="utf-8").strip()
