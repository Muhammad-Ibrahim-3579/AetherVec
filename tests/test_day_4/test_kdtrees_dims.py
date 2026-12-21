import math
import random
from Backend.engine.indexes.kd_tree import KDTreeIndex
from Backend.evaluation.benchmark import benchmark_index, save_benchmark_csv


class _BruteForceOracle:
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
    dims = [2, 8, 32, 128]
    n_base = 1000
    n_queries = 50
    k = 10

    rows = []
    for d in dims:
        base = [(f"doc_{i}", [rng.uniform(-10.0, 10.0) for _ in range(d)]) for i in range(n_base)]
        queries = [[rng.uniform(-10.0, 10.0) for _ in range(d)] for _ in range(n_queries)]

        bf_row = benchmark_index(f"brute_force_{d}d", _BruteForceOracle(), base, queries, k=k)
        kd_row = benchmark_index(f"kd_tree_{d}d", KDTreeIndex(dim=d), base, queries, k=k)
        rows.extend([bf_row, kd_row])
        print(bf_row)
        print(kd_row)

    save_benchmark_csv(rows, "data/day4_kdtree_dims.csv")
    print("Saved results to data/day4_kdtree_dims.csv")