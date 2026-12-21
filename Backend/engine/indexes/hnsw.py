from __future__ import annotations
import heapq
import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.structures.graph import LayeredGraph
from Backend.engine.validation import validate_allowed, validate_doc_id, validate_k, validate_vector


def _l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


class HNSWIndex(BaseIndex):
    def __init__(
        self,
        dim: Optional[int] = None,
        m: int = 16,
        ef_construction: int = 100,
        seed: int = 42,
    ) -> None:
        if m < 2:
            raise ValueError("m must be >= 2")
        if ef_construction < 1:
            raise ValueError("ef_construction must be >= 1")
        self._dim: Optional[int] = dim
        self._m: int = m
        self._m_max0: int = m * 2
        self._ef_construction: int = ef_construction
        self._ml: float = 1.0 / math.log(m)
        self._rng: random.Random = random.Random(seed)

        self._vectors: Dict[str, Tuple[float, ...]] = {}
        self._graph: LayeredGraph = LayeredGraph()
        self._entry_point: Optional[str] = None
        self._max_level: int = -1

    def _sample_level(self) -> int:
        u = max(self._rng.random(), 1e-12)
        return int(-math.log(u) * self._ml)

    def _max_neighbors(self, layer: int) -> int:
        return self._m_max0 if layer == 0 else self._m

    def _greedy_closest(self, query: Tuple[float, ...], entry_id: str, layer: int) -> Tuple[str, float]:
        curr_id = entry_id
        curr_dist = _l2_distance(query, self._vectors[curr_id])
        improved = True

        while improved:
            improved = False
            for nxt_id in self._graph.neighbors(layer, curr_id):
                dist = _l2_distance(query, self._vectors[nxt_id])
                if dist < curr_dist:
                    curr_dist = dist
                    curr_id = nxt_id
                    improved = True
        return curr_id, curr_dist

    def _search_layer(
        self,
        query: Tuple[float, ...],
        entry_id: str,
        ef: int,
        layer: int,
    ) -> List[Tuple[str, float]]:
        entry_dist = _l2_distance(query, self._vectors[entry_id])
        visited: Set[str] = {entry_id}

        candidates: List[Tuple[float, str]] = [(entry_dist, entry_id)]
        results: List[Tuple[float, str]] = [(-entry_dist, entry_id)]

        while candidates:
            cand_dist, cand_id = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if cand_dist > worst_dist and len(results) >= ef:
                break

            for nxt_id in self._graph.neighbors(layer, cand_id):
                if nxt_id in visited:
                    continue
                visited.add(nxt_id)
                nxt_dist = _l2_distance(query, self._vectors[nxt_id])
                worst_dist = -results[0][0]
                if nxt_dist < worst_dist or len(results) < ef:
                    heapq.heappush(candidates, (nxt_dist, nxt_id))
                    heapq.heappush(results, (-nxt_dist, nxt_id))
                    if len(results) > ef:
                        heapq.heappop(results)

        ordered = [(nid, -neg_d) for neg_d, nid in results]
        ordered.sort(key=lambda item: item[1])
        return ordered

    def _prune_neighbors(self, node_id: str, neighbor_ids: List[str], max_m: int) -> List[str]:
        if len(neighbor_ids) <= max_m:
            return neighbor_ids
        vec = self._vectors[node_id]
        scored = [(nid, _l2_distance(vec, self._vectors[nid])) for nid in neighbor_ids]
        scored.sort(key=lambda item: item[1])
        return [nid for nid, _ in scored[:max_m]]

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        validate_doc_id(doc_id)
        validate_vector(vector, self._dim)
        vec = tuple(float(x) for x in vector)
        if self._dim is None:
            self._dim = len(vec)
        if doc_id in self._vectors:
            raise ValueError(f"duplicate doc_id: {doc_id}")

        level = self._sample_level()
        self._vectors[doc_id] = vec
        self._graph.add_node(doc_id, level)

        if self._entry_point is None:
            self._entry_point = doc_id
            self._max_level = level
            return

        curr_id = self._entry_point
        for layer in range(self._max_level, level, -1):
            curr_id, _ = self._greedy_closest(vec, curr_id, layer)

        top_connect_layer = min(level, self._max_level)
        for layer in range(top_connect_layer, -1, -1):
            ef_candidates = self._search_layer(vec, curr_id, self._ef_construction, layer)
            if ef_candidates:
                curr_id = ef_candidates[0][0]
            max_m = self._max_neighbors(layer)
            selected = [nid for nid, _ in ef_candidates[:max_m]]

            for nid in selected:
                self._graph.add_edge(layer, doc_id, nid, bidirectional=True)
                nid_neighbors = self._graph.neighbors(layer, nid)
                if len(nid_neighbors) > max_m:
                    pruned = self._prune_neighbors(nid, nid_neighbors, max_m)
                    self._graph.set_neighbors(layer, nid, pruned)

        if level > self._max_level:
            self._max_level = level
            self._entry_point = doc_id

    def search(
        self,
        query: Sequence[float],
        k: int,
        allowed: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        validate_k(k)
        validate_allowed(allowed)
        if not self._vectors or self._entry_point is None:
            return []
        if allowed is not None and len(allowed) == 0:
            return []
        raise NotImplementedError("HNSW search is scheduled for Day 5")

    @property
    def entry_point(self) -> Optional[str]:
        return self._entry_point

    @property
    def max_level(self) -> int:
        return self._max_level

    def __len__(self) -> int:
        return len(self._vectors)