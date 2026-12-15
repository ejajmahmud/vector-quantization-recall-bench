"""Unit tests for vector_quantization_recall_bench."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from vector_quantization_recall_bench import (
    QuantizationBenchError,
    benchmark_quantization,
    binary_quantize,
    cosine_similarity,
    generate_synthetic_dataset,
    int8_quantize,
)
from vector_quantization_recall_bench.cli import main


class TestVectorQuantizationRecallBench(unittest.TestCase):
    def test_quantizers_and_cosine_accuracy(self) -> None:
        v = [0.5, -0.5, 0.25, -0.25]
        q8 = int8_quantize(v)
        self.assertEqual(len(q8.qvals), 4)
        qb = binary_quantize(v)
        self.assertEqual(qb.dim, 4)
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=6)

    def test_benchmark_orders_compression_and_recall(self) -> None:
        corpus, queries = generate_synthetic_dataset(num_docs=80, num_queries=15, dim=64, seed=7)
        report = benchmark_quantization(corpus, queries, top_k=5)
        f32 = report.modes["float32"]
        i8 = report.modes["int8"]
        b1 = report.modes["binary_1bit"]

        self.assertAlmostEqual(f32.recall_at_k, 1.0)
        self.assertGreaterEqual(i8.recall_at_k, 0.85)
        self.assertGreater(i8.compression_ratio, 3.0)
        self.assertGreater(b1.compression_ratio, 30.0)
        self.assertLess(i8.mean_abs_cosine_error, b1.mean_abs_cosine_error)

    def test_errors(self) -> None:
        with self.assertRaises(QuantizationBenchError):
            cosine_similarity([1.0, 2.0], [1.0])
        with self.assertRaises(QuantizationBenchError):
            benchmark_quantization([], [[1.0, 2.0]])
        with self.assertRaises(QuantizationBenchError):
            benchmark_quantization([[1.0, 2.0]], [[1.0, 2.0]], top_k=0)

    def test_cli_demo_and_error(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--docs", "60", "--queries", "10"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "ok")
        self.assertIn("int8", payload["report"]["modes"])

        err = io.StringIO()
        with redirect_stderr(err):
            bad_rc = main(["--demo", "--top-k", "0"])
        self.assertEqual(bad_rc, 1)


if __name__ == "__main__":
    unittest.main()
