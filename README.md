# AI Platform

A production-grade RAG + agents platform demonstrating end-to-end AI system design: ingestion, retrieval, generation, evaluation, and guardrails.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      apps/api  (FastAPI)                 │
│  /v1/chat ──► RAGService ──► RetrievalPipeline ──► LLM  │
│  /v1/search                                              │
│  /v1/feedback ──────────────────────────────► eval loop  │
└────────────────────────┬────────────────────────────────┘
                         │ vector search
              ┌──────────▼──────────┐
              │   Qdrant (vector DB) │
              └──────────▲──────────┘
                         │ embeddings + upsert
              ┌──────────┴──────────┐
              │  apps/ingestion      │
              │  PDF → chunk → embed │
              └─────────────────────┘
```

## Design decisions

**RAG over fine-tuning** — the document corpus changes frequently. RAG lets us update knowledge without retraining. Fine-tuning would be appropriate only for stable style or task adaptation.

**Semantic search + cross-encoder reranking** — bi-encoder retrieval is fast but imprecise. A cross-encoder reranker (ms-marco-MiniLM) re-scores the top-K candidates, consistently improving precision@3 in our eval set.

**Chunk size 512 tokens / 64 overlap** — empirically balances context completeness with retrieval precision. Larger chunks hurt precision; smaller chunks lose intra-paragraph context.

**Multi-provider LLM abstraction** — `libs/llm` wraps OpenAI and Anthropic behind one interface. Switching providers is a one-line config change, not a refactor.

**LLM-as-judge for faithfulness** — we extract claims from the answer and verify each against the retrieved context. This catches hallucinations that embedding similarity misses.

## Guardrails

| Layer | What it catches |
|---|---|
| `input_filter.py` | Prompt injection patterns |
| `pii_detection.py` | Email, BSN, IBAN, Dutch phone numbers |
| `output_validator.py` | Empty responses, unsupported citations |

## Evaluation

Metrics tracked per release:

| Metric | Threshold | How measured |
|---|---|---|
| Faithfulness | ≥ 0.75 | LLM claim extraction + verification |
| Answer relevance | ≥ 0.70 | Cosine similarity (question ↔ answer) |
| Latency P95 | ≤ 2000ms | Prometheus histogram |

Run against the golden dataset:
```bash
python scripts/run_eval.py data/eval_sets/golden.json
```

## Quick start

```bash
# 1. Start Qdrant
docker compose up qdrant -d

# 2. Install dependencies
pip install -e ".[dev]"

# 3. Configure environment
cp .env.example .env
# Fill in OPENAI_API_KEY or ANTHROPIC_API_KEY

# 4. Ingest documents
python scripts/ingest.py data/raw/

# 5. Start the API
uvicorn apps.api.main:app --reload

# 6. Run eval
python scripts/run_eval.py
```

## API

```
POST /v1/chat      { "question": "..." }  → { "answer": "...", "citations": [...] }
POST /v1/search    { "query": "..." }     → { "results": [...] }
POST /v1/feedback  { "question", "answer", "rating" }
GET  /health
GET  /metrics      (Prometheus)
```

## Project structure

```
apps/
  api/          FastAPI service — RAG endpoint, search, feedback
  ingestion/    PDF/web loaders, chunking, embedding pipeline
  agents/       ReAct agent with document search tool
  eval/         LLM-as-judge evaluation + regression runner
libs/
  llm/          Multi-provider client (OpenAI, Anthropic) with retry
  retrieval/    Chunking, vector store (Qdrant), reranker, pipeline
  embeddings/   Sentence-transformers wrapper
  prompts/      Versioned prompt templates + registry
  guardrails/   Input filter, PII detection, output validation
  utils/        Structured logging (structlog), settings (pydantic)
tests/
  unit/         Chunking, guardrails, prompt loading
  integration/  Full pipeline with mock vector store
  eval/         Regression gates on faithfulness + relevance
```

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| Hallucination | Faithfulness scoring + output validator |
| Prompt injection | Pattern-based input filter |
| PII leakage | PII detection + redaction before indexing |
| Embedding model drift | Pinned model version, re-index on update |
| Vendor lock-in | Provider abstraction in `libs/llm` |
