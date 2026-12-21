from __future__ import annotations
import csv
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def benchmark_index(
    name: str,
    index,
    base_vectors: Sequence[Tuple[str, Sequence[float]]],
    queries: Sequence[Sequence[float]],
    k: int = 10,
) -> Dict[str, object]:
    tracemalloc.start()
    t0 = time.perf_counter()
    for doc_id, vec in base_vectors:
        index.add(doc_id, vec)
    if hasattr(index, "build"):
        index.build()
    build_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    query_times_ms: List[float] = []
    for q in queries:
        qt0 = time.perf_counter()
        index.search(q, k)
        query_times_ms.append((time.perf_counter() - qt0) * 1000.0)

    avg_query_ms = sum(query_times_ms) / len(query_times_ms) if query_times_ms else 0.0
    qps = 1000.0 / avg_query_ms if avg_query_ms > 0 else 0.0

    return {
        "index": name,
        "num_vectors": len(base_vectors),
        "dim": len(base_vectors[0][1]) if base_vectors else 0,
        "k": k,
        "build_ms": round(build_ms, 3),
        "avg_query_ms": round(avg_query_ms, 4),
        "qps": round(qps, 2),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def save_benchmark_csv(rows: Sequence[Dict[str, object]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)