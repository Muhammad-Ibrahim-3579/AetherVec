#Abstract BaseIndex interface for all search indexes. Every search index will implement this interface.

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Set, Tuple


class BaseIndex(ABC):

    @abstractmethod
    def add(self, doc_id: str, vector: Sequence[float]) -> None:
       #insertion of a vector with its unique id into the index
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query: Sequence[float],
        k: int,
        allowed: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
       
        """Return up to k nearest (doc_id, score) pairs ordered best-to-worst.

        Args:
            query: Query vector matching the index dimension.
            k: Number of nearest neighbors to return.
            allowed:
                - None: search across all stored vectors.
                - set[str]: restrict results to IDs in this set.
                            Empty set() must return [] immediately.
        """
        raise NotImplementedError