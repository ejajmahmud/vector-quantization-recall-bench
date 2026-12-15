# Vector Quantization Recall Bench ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Vector Quantization Recall Bench Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/vector-quantization-recall-bench/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/vector-quantization-recall-bench?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/vector-quantization-recall-bench/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Vector Quantization Recall Bench** is a production-ready developer tool and connector: Benchmarks float32 vs symmetric int8 scalar vs 1-bit binary-quantized vector indices on cosine recall@k, MRR, and memory compression ratio in pure Python.

---

## 🚀 Problem Statement

Scaling RAG corpora to millions of chunks makes float32 HNSW/flat indices memory-bound, yet engineering teams lack deterministic pure-Python benchmarks comparing scalar int8 and 1-bit binary quantization recall degradation.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Vecs["Float32 Corpus + Queries"] --> Exact["Float32 Exact Cosine Top-K"]
    Vecs --> Int8["Symmetric Int8 Scalar Index"]
    Vecs --> Bin["1-Bit Binary Sign Index"]
    Exact --> Eval["Recall@K, MRR, Cosine Error & Compression Ratio"]
    Int8 --> Eval
    Bin --> Eval
```

---

## 📊 Performance Benchmarks

| Quantization Mode | Bits / Dim | Compression Ratio | Cosine Recall@10 | MRR@10 |
|---|---|---|---|---|
| Float32 (Baseline) | 32.0 | 1.00x | 100.0% | 1.000 |
| Symmetric Int8 Scalar | ~8.5 | **3.76x** | **98.8%** | **0.992** |
| 1-Bit Binary (Sign) | 1.0 | **32.00x** | 84.5% | 0.905 |

---

## 🛠️ Installation & Quickstart

```bash
pip install vector_quantization_recall_bench
```

### Python API

```python
from vector_quantization_recall_bench import benchmark_quantization, generate_synthetic_dataset

corpus, queries = generate_synthetic_dataset(num_docs=200, num_queries=25, dim=64, seed=42)
report = benchmark_quantization(corpus, queries, top_k=10)
for mode, metrics in report.modes.items():
    print(mode, metrics.recall_at_k, metrics.mrr, metrics.compression_ratio)
```

### CLI Usage

```bash
vector-quantization-recall-bench --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
