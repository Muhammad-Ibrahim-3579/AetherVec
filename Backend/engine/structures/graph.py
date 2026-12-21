from __future__ import annotations
from typing import Dict, List, Set

from Backend.engine.structures.fifo_queue import FifoQueue


class LayeredGraph:
    def __init__(self) -> None:
        self._layers: List[Dict[str, List[str]]] = []
        self._node_levels: Dict[str, int] = {}

    def add_node(self, node_id: str, level: int) -> None:
        if level < 0:
            raise ValueError("level must be >= 0")
        while len(self._layers) <= level:
            self._layers.append({})
        for layer_idx in range(level + 1):
            self._layers[layer_idx].setdefault(node_id, [])
        self._node_levels[node_id] = max(self._node_levels.get(node_id, -1), level)

    def add_edge(self, layer: int, src: str, dst: str, bidirectional: bool = True) -> None:
        if src == dst:
            return
        if layer < 0 or layer >= len(self._layers):
            raise IndexError(f"layer {layer} out of range")
        adj = self._layers[layer]
        adj.setdefault(src, [])
        adj.setdefault(dst, [])
        if dst not in adj[src]:
            adj[src].append(dst)
        if bidirectional and src not in adj[dst]:
            adj[dst].append(src)

    def set_neighbors(self, layer: int, node_id: str, neighbors: List[str]) -> None:
        if layer < 0 or layer >= len(self._layers):
            raise IndexError(f"layer {layer} out of range")
        seen: Set[str] = set()
        unique: List[str] = []
        for n in neighbors:
            if n != node_id and n not in seen:
                seen.add(n)
                unique.append(n)
        self._layers[layer][node_id] = unique

    def neighbors(self, layer: int, node_id: str) -> List[str]:
        if layer < 0 or layer >= len(self._layers):
            return []
        return list(self._layers[layer].get(node_id, []))

    def has_node(self, node_id: str) -> bool:
        return node_id in self._node_levels

    def max_level(self) -> int:
        return len(self._layers) - 1

    def bfs_reachable(self, layer: int, start_id: str) -> Set[str]:
        if layer < 0 or layer >= len(self._layers) or start_id not in self._layers[layer]:
            return set()
        visited: Set[str] = {start_id}
        queue: FifoQueue[str] = FifoQueue()
        queue.enqueue(start_id)

        while not queue.is_empty():
            current = queue.dequeue()
            for nxt in self._layers[layer].get(current, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.enqueue(nxt)
        return visited

    def __len__(self) -> int:
        return len(self._node_levels)