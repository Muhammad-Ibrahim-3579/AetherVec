"""Hierarchical Navigable Small World (HNSW) index for AetherVec."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.structures.heap import BinaryHeap


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


class HNSWIndex(BaseIndex):
    """Multi-layer HNSW approximate nearest neighbor index.

    Implements:
    - Probabilistic level generation (mL = 1 / ln(M))
    - Greedy descent through upper layers (layer > 0)
    - Beam search with ef / ef_construction on layer 0
    - Heuristic (RNG) neighbor pruning rule for higher recall
    - Filtered traversal respecting `allowed` doc IDs
    """
    def __init__(
        self,
        dim: Optional[int] = None,
        m: Optional[int] = None,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        use_heuristic: bool = True,
        seed: Optional[int] = 42,
    ) -> None:
        effective_m = m if m is not None else M
        if effective_m < 2:
            raise ValueError("M must be >= 2")

        self.dim = dim
        self.M = effective_m
        self.m = effective_m
        self.M_max0 = 2 * effective_m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.use_heuristic = use_heuristic
        self._ml = 1.0 / math.log(effective_m)
        self._rng = random.Random(seed)

        self._vectors: Dict[str, Tuple[float, ...]] = {}
        self._levels: Dict[str, int] = {}
        self._graphs: List[Dict[str, List[str]]] = []
        self._entry_point: Optional[str] = None
        self._max_level: int = -1

    def __len__(self) -> int:
        return len(self._vectors)

    @property
    def entry_point(self) -> Optional[str]:
        return self._entry_point

    @property
    def max_level(self) -> int:
        return self._max_level
    def _sample_level(self) -> int:
        r = max(self._rng.random(), 1e-12)
        return int(-math.log(r) * self._ml)

    def _ensure_layer(self, level: int) -> None:
        while len(self._graphs) <= level:
            self._graphs.append({})

    def _dist_to_vec(self, query: Sequence[float], doc_id: str) -> float:
        return _euclidean_distance(query, self._vectors[doc_id])

    def _greedy_search_layer(
        self, query: Sequence[float], entry_id: str, layer: int
    ) -> str:
        """Greedy single-node descent on an upper layer."""
        curr = entry_id
        curr_dist = self._dist_to_vec(query, curr)
        graph = self._graphs[layer]

        while True:
            improved = False
            for nbr in graph.get(curr, ()):
                d = self._dist_to_vec(query, nbr)
                if d < curr_dist:
                    curr = nbr
                    curr_dist = d
                    improved = True
            if not improved:
                break
        return curr

    def _search_layer(
        self,
        query: Sequence[float],
        entry_id: str,
        ef: int,
        layer: int,
        allowed: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Beam search on a single layer returning up to `ef` (doc_id, dist) pairs."""
        visited: Set[str] = {entry_id}
        entry_dist = self._dist_to_vec(query, entry_id)

        # Min-heap of candidates to explore (smallest distance popped first)
        candidates: BinaryHeap[Tuple[float, str]] = BinaryHeap(
            comparator=lambda a, b: a[0] < b[0]
        )
        candidates.push((entry_dist, entry_id))

        # Max-heap of best results found so far (largest distance sits at root)
        results: BinaryHeap[Tuple[float, str]] = BinaryHeap(
            comparator=lambda a, b: a[0] > b[0]
        )
        if allowed is None or entry_id in allowed:
            results.push((entry_dist, entry_id))

        graph = self._graphs[layer]

        while not candidates.is_empty():
            c_dist, c_id = candidates.pop()
            if results.size() >= ef and c_dist > results.peek()[0]:
                break

            for nbr in graph.get(c_id, ()):
                if nbr in visited:
                    continue
                visited.add(nbr)

                d = self._dist_to_vec(query, nbr)
                if results.size() < ef or d < results.peek()[0]:
                    candidates.push((d, nbr))
                    if allowed is None or nbr in allowed:
                        results.push((d, nbr))
                        if results.size() > ef:
                            results.pop()

        out: List[Tuple[str, float]] = []
        while not results.is_empty():
            dist, doc_id = results.pop()
            out.append((doc_id, dist))
        out.reverse()  # best (smallest distance) first
        return out

    def _select_neighbors(
        self,
        candidates: List[Tuple[str, float]],
        max_conn: int,
    ) -> List[str]:
        """Select up to `max_conn` neighbors using simple or heuristic (RNG) pruning."""
        if not self.use_heuristic:
            return [doc_id for doc_id, _ in candidates[:max_conn]]

        selected: List[str] = []
        for cand_id, cand_dist in candidates:
            if len(selected) >= max_conn:
                break
            cand_vec = self._vectors[cand_id]
            # RNG heuristic: keep candidate only if it is closer to the query/node
            # than to any already-selected neighbor.
            is_good = True
            for sel_id in selected:
                if _euclidean_distance(cand_vec, self._vectors[sel_id]) < cand_dist:
                    is_good = False
                    break
            if is_good:
                selected.append(cand_id)

        # Fill remaining slots with closest unselected candidates if heuristic pruned too aggressively
        if len(selected) < max_conn:
            selected_set = set(selected)
            for cand_id, _ in candidates:
                if len(selected) >= max_conn:
                    break
                if cand_id not in selected_set:
                    selected.append(cand_id)
                    selected_set.add(cand_id)
        return selected

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        vec = tuple(float(x) for x in vector)
        level = self._sample_level()
        self._vectors[doc_id] = vec
        self._levels[doc_id] = level
        self._ensure_layer(level)

        for l in range(level + 1):
            self._graphs[l].setdefault(doc_id, [])

        if self._entry_point is None:
            self._entry_point = doc_id
            self._max_level = level
            return

        curr = self._entry_point
        # 1. Greedy descent from top layer down to level + 1
        for l in range(self._max_level, level, -1):
            curr = self._greedy_search_layer(vec, curr, l)

        # 2. Beam search and bidirectional linking from min(level, max_level) down to 0
        top_insert_layer = min(level, self._max_level)
        for l in range(top_insert_layer, -1, -1):
            candidates = self._search_layer(
                vec, curr, ef=self.ef_construction, layer=l, allowed=None
            )
            max_conn = self.M_max0 if l == 0 else self.M
            neighbors = self._select_neighbors(candidates, max_conn)
            self._graphs[l][doc_id] = neighbors

            for nbr_id in neighbors:
                nbr_list = self._graphs[l][nbr_id]
                if doc_id not in nbr_list:
                    nbr_list.append(doc_id)
                if len(nbr_list) > max_conn:
                    nbr_vec = self._vectors[nbr_id]
                    scored = [
                        (n, _euclidean_distance(nbr_vec, self._vectors[n]))
                        for n in nbr_list
                    ]
                    scored.sort(key=lambda item: item[1])
                    self._graphs[l][nbr_id] = self._select_neighbors(scored, max_conn)

            if candidates:
                curr = candidates[0][0]

        if level > self._max_level:
            self._entry_point = doc_id
            self._max_level = level

    def search(
        self,
        query: Sequence[float],
        k: int,
        allowed: Optional[Set[str]] = None,
        ef: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        if self._entry_point is None or k < 1:
            return []
        if allowed is not None and len(allowed) == 0:
            return []

        q = tuple(float(x) for x in query)
        curr = self._entry_point
        for l in range(self._max_level, 0, -1):
            curr = self._greedy_search_layer(q, curr, l)

        search_ef = max(k, ef if ef is not None else self.ef_search)
        if allowed is not None:
            # Slightly expand beam under filtering so enough allowed nodes are collected
            search_ef = max(search_ef, min(len(self._vectors), k * 4))

        results = self._search_layer(q, curr, ef=search_ef, layer=0, allowed=allowed)
        return results[:k]