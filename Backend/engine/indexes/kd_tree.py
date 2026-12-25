from __future__ import annotations
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.structures.stack import Stack
from Backend.engine.structures.top_k import TopK
from Backend.engine.validation import validate_allowed, validate_doc_id, validate_k, validate_vector


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


class _KDNode:
    __slots__ = ("doc_id", "vector", "axis", "left", "right")

    def __init__(
        self,
        doc_id: str,
        vector: Tuple[float, ...],
        axis: int,
        left: Optional[_KDNode] = None,
        right: Optional[_KDNode] = None,
    ) -> None:
        self.doc_id = doc_id
        self.vector = vector
        self.axis = axis
        self.left = left
        self.right = right


class KDTreeIndex(BaseIndex):
    def __init__(self, dim: Optional[int] = None) -> None:
        self._dim: Optional[int] = dim
        self._items: List[Tuple[str, Tuple[float, ...]]] = []
        self._root: Optional[_KDNode] = None
        self._dirty: bool = False

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        doc_id = validate_doc_id(doc_id)
        vec = validate_vector(vector, self._dim)
        if self._dim is None:
            self._dim = len(vec)
        self._items.append((doc_id, vec))
        # marking tree as needing a rebuild before the next search
        self._dirty = True

    def build(self) -> None:
        if not self._items:
            self._root = None
            self._dirty = False
            return
        self._root = self._build_iterative(list(self._items))
        self._dirty = False

    def _build_iterative(self, items: List[Tuple[str, Tuple[float, ...]]]) -> _KDNode:
        assert self._dim is not None
        items.sort(key=lambda item: item[1][0])
        mid = len(items) // 2
        doc_id, vec = items[mid]
        root = _KDNode(doc_id, vec, axis=0)

        # pushing (parent, is_left, subset, depth) onto our custom stack
        stack: Stack[Tuple[_KDNode, bool, List[Tuple[str, Tuple[float, ...]]], int]] = Stack()
        if items[:mid]:
            stack.push((root, True, items[:mid], 1))
        if items[mid + 1 :]:
            stack.push((root, False, items[mid + 1 :], 1))

        while not stack.is_empty():
            parent, is_left, subset, depth = stack.pop()
            axis = depth % self._dim
            subset.sort(key=lambda item: item[1][axis])
            m = len(subset) // 2
            c_id, c_vec = subset[m]
            node = _KDNode(c_id, c_vec, axis=axis)
            if is_left:
                parent.left = node
            else:
                parent.right = node
            if subset[:m]:
                stack.push((node, True, subset[:m], depth + 1))
            if subset[m + 1 :]:
                stack.push((node, False, subset[m + 1 :], depth + 1))

        return root

    def search(
        self,
        query: Sequence[float],
        k: int,
        allowed: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        k = validate_k(k)
        allowed = validate_allowed(allowed)
        if not self._items:
            return []
        q = validate_vector(query, self._dim)
        if self._dirty or self._root is None:
            self.build()
        if self._root is None:
            return []

        topk = TopK(k)
        stack: Stack[Tuple[_KDNode, float]] = Stack()
        stack.push((self._root, 0.0))

        while not stack.is_empty():
            node, min_possible_dist = stack.pop()
            # pruning branches that cannot possibly beat our current k-th best
            if len(topk) == k and min_possible_dist >= topk.worst_distance():
                continue

            if allowed is None or node.doc_id in allowed:
                dist = _euclidean_distance(q, node.vector)
                topk.add(node.doc_id, dist)

            axis = node.axis
            diff = q[axis] - node.vector[axis]
            near = node.left if diff <= 0 else node.right
            far = node.right if diff <= 0 else node.left

            # pushing far branch first so the stack pops the near branch first
            if far is not None:
                stack.push((far, abs(diff)))
            if near is not None:
                stack.push((near, 0.0))

        return topk.results()

    def __len__(self) -> int:
        return len(self._items)