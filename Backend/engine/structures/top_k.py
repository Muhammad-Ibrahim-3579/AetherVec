

from __future__ import annotations
from typing import List, Tuple
from Backend.engine.structures.heap import BinaryHeap


class TopK:
    """Tracks the k items with the smallest distance (lower score = better).

    Internally uses a max-heap of capacity k so the worst kept item sits at
    the root and can be evicted in O(log k).
    """

    def __init__(self, k: int) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k!r}")
        self._k = k
        # Max-heap ordered by distance (larger distance sits at root).
        # Ties break by reverse doc_id so larger doc_id is evicted first.
        self._heap: BinaryHeap[Tuple[float, str]] = BinaryHeap(
            comparator=lambda a, b: a > b
        )

    @property
    def k(self) -> int:
        return self._k

    def add(self, doc_id: str, distance: float) -> None:
        """Consider a (doc_id, distance) candidate."""
        entry = (distance, doc_id)
        if self._heap.size() < self._k:
            self._heap.push(entry)
        elif entry < self._heap.peek():
            self._heap.pop()
            self._heap.push(entry)

    def results(self) -> List[Tuple[str, float]]:
        """Return kept items ordered best-to-worst as (doc_id, distance)."""
        # Drain a copy so results() can be called safely without mutating TopK
        temp = BinaryHeap[Tuple[float, str]](comparator=lambda a, b: a > b)
        temp._data = list(self._heap._data)
        ordered: List[Tuple[str, float]] = []
        while not temp.is_empty():
            dist, doc_id = temp.pop()
            ordered.append((doc_id, dist))
        ordered.reverse()
        return ordered

    def __len__(self) -> int:
        return self._heap.size()
    
    def worst_distance(self) -> float:
        return self._heap.peek()[0]