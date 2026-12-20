"""Recall@K evaluation helper for AetherVec."""

from __future__ import annotations
from typing import Optional, Sequence, Set
from Backend.engine.indexes.base_index import BaseIndex


def recall_at_k(
    index: BaseIndex,
    ground_truth_index: BaseIndex,
    queries: Sequence[Sequence[float]],
    k: int,
    allowed: Optional[Set[str]] = None,
) -> float:
    
    if not queries:
        return 0.0
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    total_recall = 0.0
    valid_queries = 0

    for query in queries:
        true_ids = {
            doc_id for doc_id, _ in ground_truth_index.search(query, k, allowed=allowed)
        }
        if not true_ids:
            continue
        pred_ids = {
            doc_id for doc_id, _ in index.search(query, k, allowed=allowed)
        }
        total_recall += len(pred_ids & true_ids) / len(true_ids)
        valid_queries += 1

    if valid_queries == 0:
        return 0.0
    return total_recall / valid_queries