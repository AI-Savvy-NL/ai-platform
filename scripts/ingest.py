#!/usr/bin/env python3
"""Ingest a PDF or directory of PDFs into the vector store."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from apps.ingestion.pipeline import ingest_pdf
from libs.utils.logging import configure_logging

configure_logging()


async def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/ingest.py <path_to_pdf_or_dir>")
        sys.exit(1)

    path = Path(sys.argv[1])
    if path.is_dir():
        pdfs = list(path.glob("**/*.pdf"))
        print(f"Ingesting {len(pdfs)} PDFs...")
        for pdf in pdfs:
            n = await ingest_pdf(pdf)
            print(f"  {pdf.name}: {n} chunks")
    else:
        n = await ingest_pdf(path)
        print(f"Done: {n} chunks ingested")


if __name__ == "__main__":
    asyncio.run(main())
