"""Vector Quantization Recall Bench: float32 vs int8 vs 1-bit binary recall & compression."""
from .core import (
    QuantizationBenchError,
    QuantizationBenchmarkReport,
    QuantizationModeMetrics,
    benchmark_quantization,
    binary_quantize,
    cosine_similarity,
    generate_synthetic_dataset,
    int8_quantize,
)

__version__ = "0.1.0"
__all__ = [
    "QuantizationBenchError",
    "QuantizationBenchmarkReport",
    "QuantizationModeMetrics",
    "benchmark_quantization",
    "binary_quantize",
    "cosine_similarity",
    "generate_synthetic_dataset",
    "int8_quantize",
]
