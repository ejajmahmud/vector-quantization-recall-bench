"""CLI entrypoint for vector-quantization-recall-bench."""
import argparse
import json
import sys
from typing import List, Optional

from .core import (
    QuantizationBenchError,
    benchmark_quantization,
    generate_synthetic_dataset,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vector-quantization-recall-bench",
        description="Benchmark float32 vs symmetric int8 vs 1-bit binary vector indices.",
    )
    parser.add_argument("--docs", type=int, default=160, help="Number of corpus vectors")
    parser.add_argument("--queries", type=int, default=20, help="Number of query vectors")
    parser.add_argument("--dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K cutoff for recall/MRR")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--demo", action="store_true", help="Run built-in synthetic benchmark")
    args = parser.parse_args(argv)

    try:
        corpus, queries = generate_synthetic_dataset(
            num_docs=args.docs,
            num_queries=args.queries,
            dim=args.dim,
            seed=args.seed,
        )
        report = benchmark_quantization(corpus, queries, top_k=args.top_k)
        print(json.dumps({"status": "ok", "report": report.to_dict()}, indent=2))
        return 0
    except QuantizationBenchError as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
