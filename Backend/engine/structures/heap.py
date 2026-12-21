
from __future__ import annotations
from typing import Callable, Generic, List, Optional, TypeVar

T = TypeVar("T")


class BinaryHeap(Generic[T]):


    def __init__(
        self,
        comparator: Optional[Callable[[T, T], bool]] = None,
    ) -> None:
        self._data: List[T] = []
        self._before: Callable[[T, T], bool] = (
            comparator if comparator is not None else (lambda a, b: a < b)  # type: ignore[operator]
        )

    def push(self, item: T) -> None:
        """Insert an item in O(log n)."""
        self._data.append(item)
        self._sift_up(len(self._data) - 1)

    def pop(self) -> T:
        """Remove and return the highest-priority item in O(log n)."""
        if not self._data:
            raise IndexError("pop from empty BinaryHeap")
        top = self._data[0]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return top

    def peek(self) -> T:
        """Return the highest-priority item without removing it in O(1)."""
        if not self._data:
            raise IndexError("peek from empty BinaryHeap")
        return self._data[0]

    def size(self) -> int:
        return len(self._data)

    def is_empty(self) -> bool:
        return len(self._data) == 0

    def __len__(self) -> int:
        return len(self._data)

    def _sift_up(self, idx: int) -> None:
        while idx > 0:
            parent = (idx - 1) // 2
            if self._before(self._data[idx], self._data[parent]):
                self._data[idx], self._data[parent] = (
                    self._data[parent],
                    self._data[idx],
                )
                idx = parent
            else:
                break

    def _sift_down(self, idx: int) -> None:
        n = len(self._data)
        while True:
            best = idx
            left = 2 * idx + 1
            right = 2 * idx + 2

            if left < n and self._before(self._data[left], self._data[best]):
                best = left
            if right < n and self._before(self._data[right], self._data[best]):
                best = right

            if best == idx:
                break
            self._data[idx], self._data[best] = self._data[best], self._data[idx]
            idx = best