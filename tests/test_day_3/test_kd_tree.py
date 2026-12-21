import math
import random
from Backend.engine.indexes.kd_tree import KDTreeIndex


def _brute_force_search(items, query, k, allowed=None):
    scored = []
    for doc_id, vec in items:
        if allowed is not None and doc_id not in allowed:
            continue
        dist = math.sqrt(sum((a - b) * (a - b) for a, b in zip(query, vec)))
        scored.append((doc_id, dist))
    scored.sort(key=lambda x: x[1])
    return scored[:k]


def test_kd_tree_matches_brute_force_1000_8d():
    rng = random.Random(42)
    items = [(f"doc_{i}", [rng.uniform(-10.0, 10.0) for _ in range(8)]) for i in range(1000)]

    tree = KDTreeIndex(dim=8)
    for doc_id, vec in items:
        tree.add(doc_id, vec)
    tree.build()

    for _ in range(25):
        query = [rng.uniform(-10.0, 10.0) for _ in range(8)]
        expected = _brute_force_search(items, query, k=10)
        actual = tree.search(query, k=10)
        assert [doc_id for doc_id, _ in actual] == [doc_id for doc_id, _ in expected]


def test_kd_tree_respects_allowed_filter():
    rng = random.Random(7)
    items = [(f"doc_{i}", [rng.uniform(-1.0, 1.0) for _ in range(4)]) for i in range(200)]
    allowed = {f"doc_{i}" for i in range(0, 200, 5)}

    tree = KDTreeIndex(dim=4)
    for doc_id, vec in items:
        tree.add(doc_id, vec)
    tree.build()

    query = [0.1, -0.2, 0.3, 0.0]
    expected = _brute_force_search(items, query, k=5, allowed=allowed)
    actual = tree.search(query, k=5, allowed=allowed)
    assert [doc_id for doc_id, _ in actual] == [doc_id for doc_id, _ in expected]