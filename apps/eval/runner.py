import asyncio
import json
from datetime import datetime
from pathlib import Path

import structlog

from apps.eval.metrics.faithfulness import faithfulness_score
from apps.eval.metrics.relevance import answer_relevance_score
from apps.api.services.rag_service import RAGService
from apps.api.schemas.chat import ChatRequest

logger = structlog.get_logger(__name__)


async def run_eval(dataset_path: str | Path, output_dir: str | Path = "apps/eval/reports") -> dict:
    dataset = json.loads(Path(dataset_path).read_text())
    service = RAGService()
    results = []

    for sample in dataset:
        question = sample["question"]
        expected = sample.get("expected_answer", "")
        contexts = sample.get("contexts", [])

        request = ChatRequest(question=question)
        response = await service.answer(request)

        faith = await faithfulness_score(response.answer, [c.text for c in response.citations] or contexts)
        relevance = answer_relevance_score(question, response.answer)

        results.append({
            "question": question,
            "answer": response.answer,
            "faithfulness": faith,
            "relevance": relevance,
            "latency_ms": response.latency_ms,
        })
        logger.info("eval.sample", faithfulness=faith, relevance=relevance)

    summary = {
        "timestamp": datetime.utcnow().isoformat(),
        "n": len(results),
        "avg_faithfulness": sum(r["faithfulness"] for r in results) / len(results),
        "avg_relevance": sum(r["relevance"] for r in results) / len(results),
        "avg_latency_ms": sum(r["latency_ms"] for r in results) / len(results),
        "samples": results,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(summary, indent=2))
    logger.info("eval.done", report=str(report_path), avg_faithfulness=summary["avg_faithfulness"])
    return summary
