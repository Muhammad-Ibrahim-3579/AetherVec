import pytest

from Backend.engine.structures.fifo_queue import FifoQueue
from Backend.engine.structures.linked_list import LinkedList
from Backend.engine.structures.stack import Stack


def test_linked_list_operations() -> None:
    ll = LinkedList()
    assert ll.is_empty()
    assert len(ll) == 0

    ll.append(2)
    ll.append(3)
    ll.prepend(1)
    assert list(ll) == [1, 2, 3]
    assert len(ll) == 3
    assert ll.peek_front() == 1

    assert ll.pop_front() == 1
    assert ll.pop_front() == 2
    assert ll.pop_front() == 3
    assert ll.is_empty()

    with pytest.raises(IndexError):
        ll.pop_front()


def test_stack_lifo() -> None:
    s = Stack()
    for i in range(5):
        s.push(i)
    assert len(s) == 5
    assert s.peek() == 4
    assert [s.pop() for _ in range(5)] == [4, 3, 2, 1, 0]
    assert s.is_empty()

    with pytest.raises(IndexError):
        s.pop()


def test_fifo_queue() -> None:
    q = FifoQueue()
    for i in range(5):
        q.enqueue(i)
    assert len(q) == 5
    assert q.peek() == 0
    assert [q.dequeue() for _ in range(5)] == [0, 1, 2, 3, 4]
    assert q.is_empty()

    with pytest.raises(IndexError):
        q.dequeue()