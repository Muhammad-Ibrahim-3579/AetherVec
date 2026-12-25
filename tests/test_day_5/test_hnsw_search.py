"""Day 5 HNSW search & recall verification tests."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.indexes.hnsw import HNSWIndex
from Backend.evaluation.recall import recall_at_k


class _BruteForceOracle(BaseIndex):
    def __init__(self) -> None:
        self._items: Dict[str, Tuple[float, ...]] = {}

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        self._items[doc_id] = tuple(float(x) for x in vector)

    def search(
        self,
        query: Sequence[float],
        k: int,
        allowed: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        if allowed is not None and len(allowed) == 0:
            return []
        scored: List[Tuple[str, float]] = []
        for doc_id, vec in self._items.items():
            if allowed is not None and doc_id not in allowed:
                continue
            dist = math.sqrt(sum((a - b) * (a - b) for a, b in zip(query, vec)))
            scored.append((doc_id, dist))
        scored.sort(key=lambda item: item[1])
        return scored[:k]


def test_hnsw_recall_at_10_on_5k_vectors() -> None:
    rng = random.Random(42)
    dim = 16
    n_base = 5000
    n_queries = 50

    hnsw = HNSWIndex(M=16, ef_construction=100, ef_search=50, use_heuristic=True, seed=42)
    oracle = _BruteForceOracle()

    for i in range(n_base):
        doc_id = f"doc_{i}"
        vec = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        hnsw.add(doc_id, vec)
        oracle.add(doc_id, vec)

    queries = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(n_queries)]
    score = recall_at_k(hnsw, oracle, queries, k=10)
    assert score >= 0.9, f"Expected Recall@10 >= 0.9 at ef=50, got {score:.4f}"


def test_hnsw_filtered_search_respects_allowed() -> None:
    rng = random.Random(7)
    hnsw = HNSWIndex(M=8, ef_construction=50, ef_search=50, use_heuristic=True, seed=7)
    allowed: Set[str] = set()

    for i in range(200):
        doc_id = f"d_{i}"
        hnsw.add(doc_id, [rng.uniform(-1.0, 1.0) for _ in range(8)])
        if i % 5 == 0:
            allowed.add(doc_id)

    res = hnsw.search([0.0] * 8, k=10, allowed=allowed, ef=50)
    assert len(res) == 10
    assert all(doc_id in allowed for doc_id, _ in res)
    assert hnsw.search([0.0] * 8, k=5, allowed=set()) == []