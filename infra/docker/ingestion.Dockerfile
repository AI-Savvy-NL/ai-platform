FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

COPY apps/ingestion/ apps/ingestion/
COPY libs/ libs/
COPY scripts/ scripts/

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "scripts/ingest.py"]
