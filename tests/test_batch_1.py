import math
import random
import pytest

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.record import VectorRecord
from Backend.engine.structures.heap import BinaryHeap
from Backend.engine.structures.top_k import TopK
from Backend.engine.validation import (
    validate_allowed,
    validate_doc_id,
    validate_k,
    validate_vector,
)
from Backend.evaluation.recall import recall_at_k


# --- Foundation tests ---

def test_vector_record_create_and_immutable():
    rec = VectorRecord.create("d1", [1, 2.5, 3], {"year": 2024})
    assert rec.doc_id == "d1"
    assert rec.vector == (1.0, 2.5, 3.0)
    assert rec.dim == 3
    assert rec.metadata == {"year": 2024}

    with pytest.raises(Exception):
        rec.doc_id = "d2"  # type: ignore[misc]

    with pytest.raises(ValueError):
        VectorRecord.create("   ", [1.0, 2.0])


def test_validation_guardrails():
    assert validate_doc_id("doc_1") == "doc_1"
    with pytest.raises(ValueError):
        validate_doc_id("")

    assert validate_vector([1, 2, 3], expected_dim=3) == (1.0, 2.0, 3.0)
    with pytest.raises(ValueError):
        validate_vector([1, 2], expected_dim=3)
    with pytest.raises(ValueError):
        validate_vector([1.0, float("nan")])
    with pytest.raises(TypeError):
        validate_vector([1.0, True])

    assert validate_k(5) == 5
    with pytest.raises(ValueError):
        validate_k(0)
    with pytest.raises(ValueError):
        validate_k(True)  # type: ignore[arg-type]

    assert validate_allowed(None) is None
    assert validate_allowed({"a", "b"}) == {"a", "b"}
    with pytest.raises(TypeError):
        validate_allowed(["a", "b"])  # type: ignore[arg-type]


# --- Heap & TopK tests ---

def test_min_and_max_heap():
    values = [42, 7, 19, 3, 25, 11, 7]

    min_h = BinaryHeap[int]()
    for v in values:
        min_h.push(v)
    assert min_h.size() == len(values)
    assert min_h.peek() == 3
    assert [min_h.pop() for _ in range(len(values))] == sorted(values)

    max_h = BinaryHeap[int](comparator=lambda a, b: a > b)
    for v in values:
        max_h.push(v)
    assert max_h.peek() == 42
    assert [max_h.pop() for _ in range(len(values))] == sorted(values, reverse=True)


def test_top_k_matches_sorted_oracle():
    rng = random.Random(42)
    items = [(f"doc_{i}", rng.uniform(0.0, 100.0)) for i in range(200)]
    k = 10

    tk = TopK(k)
    for doc_id, dist in items:
        tk.add(doc_id, dist)

    expected = [(doc_id, dist) for dist, doc_id in sorted((d, i) for i, d in items)[:k]]
    assert tk.results() == expected
    # Calling results() again must not empty TopK
    assert len(tk) == k


# --- Recall@K test ---

class _DummyBruteForce(BaseIndex):
    def __init__(self) -> None:
        self._items = []

    def add(self, doc_id, vector) -> None:
        self._items.append((doc_id, tuple(vector)))

    def search(self, query, k, allowed=None):
        if allowed is not None and len(allowed) == 0:
            return []
        tk = TopK(k)
        for doc_id, vec in self._items:
            if allowed is not None and doc_id not in allowed:
                continue
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(query, vec)))
            tk.add(doc_id, dist)
        return tk.results()


def test_recall_brute_force_vs_self_is_one():
    bf = _DummyBruteForce()
    rng = random.Random(7)
    for i in range(50):
        bf.add(f"d{i}", [rng.random() for _ in range(4)])

    queries = [[rng.random() for _ in range(4)] for _ in range(10)]
    assert recall_at_k(bf, bf, queries, k=10) == 1.0