import math
import random
from Backend.engine.indexes.kd_tree import KDTreeIndex
from Backend.evaluation.benchmark import benchmark_index, save_benchmark_csv


class _BruteForceBaseline:
    def __init__(self) -> None:
        self._items = []

    def add(self, doc_id, vector) -> None:
        self._items.append((doc_id, tuple(vector)))

    def search(self, query, k, allowed=None):
        scored = []
        for doc_id, vec in self._items:
            if allowed is not None and doc_id not in allowed:
                continue
            dist = math.sqrt(sum((a - b) * (a - b) for a, b in zip(query, vec)))
            scored.append((doc_id, dist))
        scored.sort(key=lambda x: x[1])
        return scored[:k]


if __name__ == "__main__":
    rng = random.Random(42)
    base = [(f"doc_{i}", [rng.uniform(-10.0, 10.0) for _ in range(8)]) for i in range(1000)]
    queries = [[rng.uniform(-10.0, 10.0) for _ in range(8)] for _ in range(50)]

    rows = [
        benchmark_index("brute_force", _BruteForceBaseline(), base, queries, k=10),
        benchmark_index("kd_tree", KDTreeIndex(dim=8), base, queries, k=10),
    ]
    save_benchmark_csv(rows, "data/day3_baseline.csv")
    for row in rows:
        print(row)