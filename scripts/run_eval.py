#!/usr/bin/env python3
"""Run evaluation against the golden dataset."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from apps.eval.runner import run_eval
from libs.utils.logging import configure_logging

configure_logging()


async def main() -> None:
    dataset = sys.argv[1] if len(sys.argv) > 1 else "data/eval_sets/golden.json"
    summary = await run_eval(dataset)
    print(f"\nEval Results:")
    print(f"  Samples:          {summary['n']}")
    print(f"  Faithfulness:     {summary['avg_faithfulness']:.3f}")
    print(f"  Relevance:        {summary['avg_relevance']:.3f}")
    print(f"  Avg latency (ms): {summary['avg_latency_ms']:.0f}")


if __name__ == "__main__":
    asyncio.run(main())
