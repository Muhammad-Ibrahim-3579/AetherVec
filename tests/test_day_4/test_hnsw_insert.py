import random
from Backend.engine.indexes.hnsw import HNSWIndex
from Backend.engine.structures.graph import LayeredGraph


def test_layered_graph_bfs_and_edges() -> None:
    g = LayeredGraph()
    g.add_node("a", level=1)
    g.add_node("b", level=0)
    g.add_node("c", level=0)
    g.add_edge(0, "a", "b")
    g.add_edge(0, "b", "c")

    assert g.has_node("a")
    assert g.max_level() == 1
    assert g.bfs_reachable(0, "a") == {"a", "b", "c"}
    assert g.bfs_reachable(1, "a") == {"a"}


def test_hnsw_inserts_5000_vectors() -> None:
    rng = random.Random(123)
    hnsw = HNSWIndex(dim=8, m=12, ef_construction=40, seed=42)

    for i in range(5000):
        vec = [rng.uniform(-1.0, 1.0) for _ in range(8)]
        hnsw.add(f"doc_{i}", vec)

    assert len(hnsw) == 5000
    assert hnsw.entry_point is not None
    assert hnsw.max_level >= 0