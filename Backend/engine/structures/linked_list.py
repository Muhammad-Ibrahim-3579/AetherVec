
from __future__ import annotations
from typing import Generic, Iterator, Optional, TypeVar

T = TypeVar("T")


class _Node(Generic[T]):
   
    __slots__ = ("value", "next")    # slots used for less memory head

    def __init__(self, value: T, next_node: Optional[_Node[T]] = None) -> None:
        self.value = value
        self.next = next_node


class LinkedList(Generic[T]):
    
    def __init__(self) -> None:
        self._head: Optional[_Node[T]] = None
        self._tail: Optional[_Node[T]] = None
        self._size: int = 0

    def append(self, value: T) -> None:
      #inserting a value at tail
        node = _Node(value)
        if self._tail is None:
            self._head = self._tail = node
        else:
            self._tail.next = node
            self._tail = node
        self._size += 1

    def prepend(self, value: T) -> None:
        #Insertion of value at the head.
        node = _Node(value, self._head)
        self._head = node
        if self._tail is None:
            self._tail = node
        self._size += 1

    def pop_front(self) -> T:
        #Remove and return the head value in O(1).  
        if self._head is None:
            raise IndexError("pop_front from empty LinkedList")
        value = self._head.value
        self._head = self._head.next
        if self._head is None:
            self._tail = None
        self._size -= 1
        return value

    def peek_front(self) -> T:
        #Return the head value without removing it in O(1).
        if self._head is None:
            raise IndexError("peek_front from empty LinkedList")
        return self._head.value

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        curr = self._head
        while curr is not None:
            yield curr.value
            curr = curr.next

    def __repr__(self) -> str:
        items = ", ".join(repr(x) for x in self)
        return f"LinkedList([{items}])"