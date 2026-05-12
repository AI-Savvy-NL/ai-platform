from pathlib import Path

import pypdf


def load_pdf(path: str | Path) -> list[dict]:
    reader = pypdf.PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "metadata": {"source": str(path), "page": i + 1}})
    return pages
