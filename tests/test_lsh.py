"""Tests and Recall@10 sanity check for LSHIndex."""

import random
import pytest

from Backend.engine.indexes.brute_force import BruteForceIndex
from Backend.engine.indexes.lsh import LSHIndex
from Backend.evaluation.recall import recall_at_k


def _random_vectors(n: int, dim: int, seed: int = 123):
    rng = random.Random(seed)
    return [
        (f"doc_{i}", [rng.gauss(0.0, 1.0) for _ in range(dim)])
        for i in range(n)
    ]


def test_lsh_basic_insert_and_search():
    lsh = LSHIndex(num_bits=6, num_tables=8, seed=42)
    lsh.add("a", [1.0, 0.0, 0.0])
    lsh.add("b", [0.95, 0.05, 0.0])
    lsh.add("c", [-1.0, 0.0, 0.0])

    assert len(lsh) == 3
    results = lsh.search([1.0, 0.0, 0.0], k=2)
    assert len(results) >= 1
    assert results[0][0] == "a"
    assert results[0][1] == pytest.approx(0.0, abs=1e-6)


def test_lsh_respects_allowed_filter():
    lsh = LSHIndex(num_bits=6, num_tables=8, seed=42)
    lsh.add("a", [1.0, 0.0])
    lsh.add("b", [0.9, 0.1])
    lsh.add("c", [0.85, 0.15])

    allowed = {"b", "c"}
    results = lsh.search([1.0, 0.0], k=3, allowed=allowed)
    ids = {doc_id for doc_id, _ in results}
    assert ids.issubset(allowed)
    assert "a" not in ids

    # Empty allowed set returns empty list
    assert lsh.search([1.0, 0.0], k=3, allowed=set()) == []


def test_lsh_empty_index():
    lsh = LSHIndex()
    assert lsh.search([1.0, 0.0, 0.0], k=5) == []


def test_lsh_recall_at_10():
    dim = 16
    docs = _random_vectors(200, dim, seed=7)
    queries = [vec for _, vec in _random_vectors(20, dim, seed=99)]

    bf = BruteForceIndex()
    lsh = LSHIndex(num_bits=6, num_tables=16, seed=42)

    for doc_id, vec in docs:
        bf.add(doc_id, vec)
        lsh.add(doc_id, vec)

    score = recall_at_k(bf, lsh, queries, k=10)
    print(f"\nLSH Recall@10 (200 vecs, {dim}D, 6 bits, 16 tables): {score:.3f}")
    assert score >= 0.70