
from __future__ import annotations
from typing import Generic, TypeVar

from Backend.engine.structures.linked_list import LinkedList

T = TypeVar("T")


class FifoQueue(Generic[T]):
    
    def __init__(self) -> None:
        self._list: LinkedList[T] = LinkedList()

    def enqueue(self, value: T) -> None:
        self._list.append(value)

    def dequeue(self) -> T:
        if self._list.is_empty():
            raise IndexError("dequeue from empty FifoQueue")
        return self._list.pop_front()

    def peek(self) -> T:
        if self._list.is_empty():
            raise IndexError("peek from empty FifoQueue")
        return self._list.peek_front()

    def is_empty(self) -> bool:
        return self._list.is_empty()

    def __len__(self) -> int:
        return len(self._list)