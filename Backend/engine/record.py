
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Sequence, Tuple

#VectorRecord represents a single stored vector with its ID and optional metadata. It is immutable (frozen) to ensure that once created, the record cannot be modified.
@dataclass(frozen=True)
class VectorRecord:
    # Represents a single stored vector with its ID and optional metadata.

    doc_id: str
    vector: Tuple[float, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        doc_id: str,
        vector: Sequence[float],
        metadata: Dict[str, Any] | None = None,
    ) -> VectorRecord:
        #Create a new VectorRecord instance with validation.
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        return cls(
            doc_id=doc_id,
            vector=tuple(float(x) for x in vector),
            metadata=dict(metadata) if metadata is not None else {},
        )

    @property
    def dim(self) -> int:
        return len(self.vector)