# * Input Validation Guard for this project. Providing function to validate doc_id, vector, k, and allowed parameters. Ensures that inputs are of the correct type and meet the expected constraints.

from __future__ import annotations
import math
from typing import Optional, Sequence, Set


def validate_doc_id(doc_id: object) -> str:
    """Ensure doc_id is a non-empty, non-whitespace string."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    return doc_id

# TODO: You have to check this validation algorithm.

def validate_vector(
    vector: Sequence[float],
    expected_dim: Optional[int] = None,
) -> tuple[float, ...]:
    """Ensure vector is non-empty, finite, numeric, and matches expected_dim."""
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
        raise TypeError("vector must be a sequence of numbers")
    if len(vector) == 0:
        raise ValueError("vector must not be empty")
    if expected_dim is not None and len(vector) != expected_dim:
        raise ValueError(
            f"dimension mismatch: expected {expected_dim}, got {len(vector)}"
        )

    out = []
    for x in vector:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise TypeError(f"vector element must be a number, got {type(x).__name__}")
        val = float(x)
        if not math.isfinite(val):
            raise ValueError("vector elements must be finite (no NaN or Inf)")
        out.append(val)
    return tuple(out)


def validate_k(k: int) -> int:
    """Ensure k is a positive integer (>= 1)."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    return k


def validate_allowed(allowed: Optional[Set[str]]) -> Optional[Set[str]]:
    """Ensure allowed is None (no filter) or a set of IDs."""
    if allowed is not None and not isinstance(allowed, set):
        raise TypeError("allowed must be a set of doc_ids or None")
    return allowed