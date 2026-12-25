"""Multi-table random-hyperplane LSH index for AetherVec."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.structures.top_k import TopK
from Backend.engine.validation import (
    validate_allowed,
    validate_doc_id,
    validate_k,
    validate_vector,
)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


class LSHIndex(BaseIndex):
    """Random-hyperplane Locality-Sensitive Hashing (LSH) index."""

    def __init__(
        self,
        num_bits: int = 8,
        num_tables: int = 10,
        seed: int = 42,
        dim: Optional[int] = None,
    ) -> None:
        if num_bits < 1:
            raise ValueError("num_bits must be >= 1")
        if num_tables < 1:
            raise ValueError("num_tables must be >= 1")

        self._num_bits = num_bits
        self._num_tables = num_tables
        self._rng = random.Random(seed)
        self._dim: Optional[int] = dim

        self._vectors: Dict[str, Tuple[float, ...]] = {}
        self._tables_planes: List[List[Tuple[float, ...]]] = []
        self._tables_buckets: List[Dict[int, List[str]]] = [
            {} for _ in range(num_tables)
        ]

    def _init_tables(self, dim: int) -> None:
        """Create random hyperplanes for every table once dimension is known."""
        self._dim = dim
        self._tables_planes = [
            [
                tuple(self._rng.gauss(0.0, 1.0) for _ in range(dim))
                for _ in range(self._num_bits)
            ]
            for _ in range(self._num_tables)
        ]

    def _hash(self, vector: Sequence[float], table_idx: int) -> int:
        """Return the bit-signature string packed as an int for one table."""
        sig = 0
        for plane in self._tables_planes[table_idx]:
            sig = (sig << 1) | (1 if _dot(vector, plane) >= 0.0 else 0)
        return sig

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        doc_id = validate_doc_id(doc_id)
        vec = validate_vector(vector, self._dim)
        if not self._tables_planes:
            self._init_tables(len(vec))

        self._vectors[doc_id] = vec
        for t in range(self._num_tables):
            sig = self._hash(vec, t)
            self._tables_buckets[t].setdefault(sig, []).append(doc_id)

    def search(
        self,
        query: Sequence[float],
        k: int,
        allowed: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        k = validate_k(k)
        allowed = validate_allowed(allowed)
        if allowed is not None and len(allowed) == 0:
            return []
        if not self._vectors:
            return []

        q = validate_vector(query, self._dim)

        # 1. Gather unique candidates from every table
        candidates: Set[str] = set()
        for t in range(self._num_tables):
            sig = self._hash(q, t)
            for doc_id in self._tables_buckets[t].get(sig, ()):
                if allowed is None or doc_id in allowed:
                    candidates.add(doc_id)

        # 2. Exact re-ranking on just those candidates
        topk = TopK(k)
        for doc_id in candidates:
            dist = _euclidean_distance(q, self._vectors[doc_id])
            topk.add(doc_id, dist)

        return topk.results()

    def __len__(self) -> int:
        return len(self._vectors)