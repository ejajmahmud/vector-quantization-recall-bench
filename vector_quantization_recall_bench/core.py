"""Pure-Python vector quantization (float32, symmetric int8, 1-bit binary) & recall benchmark."""
import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


class QuantizationBenchError(ValueError):
    """Raised when vectors have mismatched dimensions, empty sets, or invalid parameters."""


@dataclass(frozen=True)
class Int8Vector:
    """Symmetric scalar-quantized vector with per-vector scale factor."""

    qvals: Tuple[int, ...]
    scale: float
    norm: float


@dataclass(frozen=True)
class BinaryVector:
    """1-bit sign-quantized vector packed into Python big-int bitmask."""

    bits: int
    dim: int


@dataclass(frozen=True)
class QuantizationModeMetrics:
    """Retrieval quality, error, latency, and compression metrics for one quantization mode."""

    mode: str
    recall_at_k: float
    mrr: float
    mean_abs_cosine_error: float
    bits_per_vector: float
    compression_ratio: float
    search_ms: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "mean_abs_cosine_error": round(self.mean_abs_cosine_error, 6),
            "bits_per_vector": round(self.bits_per_vector, 2),
            "compression_ratio": round(self.compression_ratio, 2),
            "search_ms": round(self.search_ms, 3),
        }


@dataclass(frozen=True)
class QuantizationBenchmarkReport:
    """Comparison across float32, int8, and binary quantization modes."""

    num_docs: int
    num_queries: int
    dim: int
    top_k: int
    modes: Dict[str, QuantizationModeMetrics]

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_docs": self.num_docs,
            "num_queries": self.num_queries,
            "dim": self.dim,
            "top_k": self.top_k,
            "modes": {k: v.to_dict() for k, v in self.modes.items()},
        }


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact float cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise QuantizationBenchError(f"Dimension mismatch: {len(a)} vs {len(b)}.")
    na = _l2_norm(a)
    nb = _l2_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def int8_quantize(vec: Sequence[float]) -> Int8Vector:
    """Symmetric scalar quantize a vector into [-127, 127] with float scale."""
    if not vec:
        raise QuantizationBenchError("Cannot quantize empty vector.")
    max_abs = max(abs(x) for x in vec)
    if max_abs == 0.0:
        return Int8Vector(qvals=tuple(0 for _ in vec), scale=1.0, norm=0.0)
    scale = max_abs / 127.0
    qvals = tuple(max(-127, min(127, int(round(x / scale)))) for x in vec)
    qnorm = math.sqrt(sum(q * q for q in qvals))
    return Int8Vector(qvals=qvals, scale=scale, norm=qnorm)


def _int8_cosine(a: Int8Vector, b: Int8Vector) -> float:
    if a.norm == 0.0 or b.norm == 0.0:
        return 0.0
    dot = sum(x * y for x, y in zip(a.qvals, b.qvals))
    return dot / (a.norm * b.norm)


def binary_quantize(vec: Sequence[float]) -> BinaryVector:
    """1-bit sign quantize vector into a packed bitset."""
    if not vec:
        raise QuantizationBenchError("Cannot quantize empty vector.")
    bits = 0
    for idx, val in enumerate(vec):
        if val >= 0.0:
            bits |= 1 << idx
    return BinaryVector(bits=bits, dim=len(vec))


def _binary_cosine(a: BinaryVector, b: BinaryVector) -> float:
    xor = a.bits ^ b.bits
    hamming = xor.bit_count() if hasattr(xor, "bit_count") else bin(xor).count("1")
    return (a.dim - 2.0 * hamming) / a.dim


def generate_synthetic_dataset(
    num_docs: int = 200,
    num_queries: int = 25,
    dim: int = 64,
    num_clusters: int = 8,
    seed: int = 42,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Generate deterministic clustered unit embeddings and nearby query vectors."""
    if num_docs < 1 or num_queries < 1 or dim < 2 or num_clusters < 1:
        raise QuantizationBenchError("Dataset sizes and dimension must be positive (dim >= 2).")
    rng = random.Random(seed)
    centers: List[List[float]] = []
    for _ in range(num_clusters):
        c = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        n = _l2_norm(c) or 1.0
        centers.append([v / n for v in c])

    def sample_near(center: Sequence[float], noise: float) -> List[float]:
        vec = [v + rng.gauss(0.0, noise) for v in center]
        n = _l2_norm(vec) or 1.0
        return [v / n for v in vec]

    docs = [sample_near(centers[i % num_clusters], 0.35) for i in range(num_docs)]
    queries = [sample_near(centers[i % num_clusters], 0.25) for i in range(num_queries)]
    return docs, queries


def _validate_vectors(corpus: Sequence[Sequence[float]], queries: Sequence[Sequence[float]]) -> int:
    if not corpus or not queries:
        raise QuantizationBenchError("Corpus and queries must be non-empty.")
    dim = len(corpus[0])
    if dim == 0:
        raise QuantizationBenchError("Vector dimension must be >= 1.")
    for v in corpus:
        if len(v) != dim:
            raise QuantizationBenchError("All corpus vectors must share identical dimension.")
    for q in queries:
        if len(q) != dim:
            raise QuantizationBenchError("All query vectors must share corpus dimension.")
    return dim


def benchmark_quantization(
    corpus: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    top_k: int = 10,
) -> QuantizationBenchmarkReport:
    """Benchmark float32, symmetric int8, and 1-bit binary retrieval against float32 truth."""
    dim = _validate_vectors(corpus, queries)
    if top_k <= 0:
        raise QuantizationBenchError("top_k must be >= 1.")
    effective_k = min(top_k, len(corpus))

    # 1. Float32 baseline
    t0 = time.perf_counter()
    f32_rankings: List[List[int]] = []
    f32_scores_all: List[List[float]] = []
    for q in queries:
        scores = [cosine_similarity(q, d) for d in corpus]
        f32_scores_all.append(scores)
        ranked = sorted(range(len(corpus)), key=lambda idx: scores[idx], reverse=True)[:effective_k]
        f32_rankings.append(ranked)
    f32_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Symmetric Int8
    int8_docs = [int8_quantize(d) for d in corpus]
    int8_queries = [int8_quantize(q) for q in queries]
    t1 = time.perf_counter()
    int8_rankings: List[List[int]] = []
    int8_err_sum = 0.0
    for qi, q8 in enumerate(int8_queries):
        scores = [_int8_cosine(q8, d8) for d8 in int8_docs]
        int8_err_sum += sum(abs(s - t) for s, t in zip(scores, f32_scores_all[qi]))
        ranked = sorted(range(len(corpus)), key=lambda idx: scores[idx], reverse=True)[:effective_k]
        int8_rankings.append(ranked)
    int8_ms = (time.perf_counter() - t1) * 1000.0

    # 3. 1-bit Binary
    bin_docs = [binary_quantize(d) for d in corpus]
    bin_queries = [binary_quantize(q) for q in queries]
    t2 = time.perf_counter()
    bin_rankings: List[List[int]] = []
    bin_err_sum = 0.0
    for qi, qb in enumerate(bin_queries):
        scores = [_binary_cosine(qb, db) for db in bin_docs]
        bin_err_sum += sum(abs(s - t) for s, t in zip(scores, f32_scores_all[qi]))
        ranked = sorted(range(len(corpus)), key=lambda idx: scores[idx], reverse=True)[:effective_k]
        bin_rankings.append(ranked)
    bin_ms = (time.perf_counter() - t2) * 1000.0

    def eval_mode(
        mode: str,
        rankings: List[List[int]],
        err_sum: float,
        bits_per_vec: float,
        elapsed_ms: float,
    ) -> QuantizationModeMetrics:
        recalls: List[float] = []
        rrs: List[float] = []
        for truth, pred in zip(f32_rankings, rankings):
            truth_set = set(truth)
            hits = len(truth_set & set(pred))
            recalls.append(hits / effective_k)
            top1 = truth[0]
            rr = 0.0
            for rank_idx, doc_id in enumerate(pred, start=1):
                if doc_id == top1:
                    rr = 1.0 / rank_idx
                    break
            rrs.append(rr)
        total_pairs = len(queries) * len(corpus)
        f32_bits = 32.0 * dim
        return QuantizationModeMetrics(
            mode=mode,
            recall_at_k=sum(recalls) / len(recalls),
            mrr=sum(rrs) / len(rrs),
            mean_abs_cosine_error=err_sum / total_pairs,
            bits_per_vector=bits_per_vec,
            compression_ratio=f32_bits / bits_per_vec,
            search_ms=elapsed_ms,
        )

    modes = {
        "float32": eval_mode("float32", f32_rankings, 0.0, 32.0 * dim, f32_ms),
        "int8": eval_mode("int8", int8_rankings, int8_err_sum, (8.0 * dim) + 32.0, int8_ms),
        "binary_1bit": eval_mode("binary_1bit", bin_rankings, bin_err_sum, float(dim), bin_ms),
    }

    return QuantizationBenchmarkReport(
        num_docs=len(corpus),
        num_queries=len(queries),
        dim=dim,
        top_k=effective_k,
        modes=modes,
    )
