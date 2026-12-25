from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.structures.top_k import TopK
from Backend.engine.validation import (
    validate_allowed,
    validate_doc_id,
    validate_k,
    validate_vector,
)


class BruteForceIndex(BaseIndex):
    def __init__(self, dim: Optional[int] = None) -> None:
        self._dim: Optional[int] = dim
        self._vectors: Dict[str, Tuple[float, ...]] = {}

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        doc_id = validate_doc_id(doc_id)
        vec = validate_vector(vector, self._dim)
        if self._dim is None:
            self._dim = len(vec)
        self._vectors[doc_id] = vec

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
        topk = TopK(k)
        for doc_id, vec in self._vectors.items():
            if allowed is not None and doc_id not in allowed:
                continue
            dist = math.sqrt(sum((a - b) * (a - b) for a, b in zip(q, vec)))
            topk.add(doc_id, dist)

        return topk.results()

    def __len__(self) -> int:
        return len(self._vectors)