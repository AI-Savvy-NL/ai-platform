"""
Regression test: ensure eval metrics don't drop below thresholds.
Run after deploying a new model or prompt version.
"""
import pytest


FAITHFULNESS_THRESHOLD = 0.75
RELEVANCE_THRESHOLD = 0.70


@pytest.mark.eval
async def test_faithfulness_regression(latest_eval_report):
    assert latest_eval_report["avg_faithfulness"] >= FAITHFULNESS_THRESHOLD, (
        f"Faithfulness dropped: {latest_eval_report['avg_faithfulness']:.2f} < {FAITHFULNESS_THRESHOLD}"
    )


@pytest.mark.eval
async def test_relevance_regression(latest_eval_report):
    assert latest_eval_report["avg_relevance"] >= RELEVANCE_THRESHOLD, (
        f"Relevance dropped: {latest_eval_report['avg_relevance']:.2f} < {RELEVANCE_THRESHOLD}"
    )
