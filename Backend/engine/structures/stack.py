
from __future__ import annotations
from typing import Generic, TypeVar

from Backend.engine.structures.linked_list import LinkedList

T = TypeVar("T")

class Stack(Generic[T]):
    # A stack implementation using a linked list.
    def __init__(self) -> None:
        self._list: LinkedList[T] = LinkedList()

    def push(self, value: T) -> None:
        self._list.prepend(value)

    def pop(self) -> T:
        if self._list.is_empty():
            raise IndexError("pop from empty Stack")
        return self._list.pop_front()

    def peek(self) -> T:
        if self._list.is_empty():
            raise IndexError("peek from empty Stack")
        return self._list.peek_front()

    def is_empty(self) -> bool:
        return self._list.is_empty()

    def __len__(self) -> int:
        return len(self._list)