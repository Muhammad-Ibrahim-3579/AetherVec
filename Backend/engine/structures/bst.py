from Backend.engine.structures.fifo_queue import FifoQueue
from Backend.engine.structures.stack import Stack


class _Node:
    def __init__(self, key, doc_id):
        self.key = key
        self.ids = [doc_id]
        self.left = None
        self.right = None


class BST:
    def __init__(self):
        self.root = None
        self.count = 0

    def insert(self, key, doc_id):
        self.count += 1
        if self.root is None:
            self.root = _Node(key, doc_id)
            return
        node = self.root
        while True:
            if key == node.key:
                node.ids.append(doc_id)
                return
            if key < node.key:
                if node.left is None:
                    node.left = _Node(key, doc_id)
                    return
                node = node.left
            else:
                if node.right is None:
                    node.right = _Node(key, doc_id)
                    return
                node = node.right

    def find(self, key):
        node = self.root
        while node is not None:
            if key == node.key:
                return list(node.ids)
            if key < node.key:
                node = node.left
            else:
                node = node.right
        return []

    def range_query(self, low=None, high=None):
        result = []
        stack = Stack()
        node = self.root
        while node is not None or not stack.is_empty():
            while node is not None:
                stack.push(node)
                if low is not None and node.key <= low:
                    node = None
                else:
                    node = node.left
            node = stack.pop()
            if (low is None or node.key >= low) and (high is None or node.key <= high):
                result.extend(node.ids)
            if high is not None and node.key >= high:
                node = None
            else:
                node = node.right
        return result

    def keys(self):
        result = []
        stack = Stack()
        node = self.root
        while node is not None or not stack.is_empty():
            while node is not None:
                stack.push(node)
                node = node.left
            node = stack.pop()
            result.append(node.key)
            node = node.right
        return result

    def size(self):
        return self.count

    def height(self):
        if self.root is None:
            return 0
        queue = FifoQueue()
        queue.enqueue((self.root, 1))
        height = 0
        while not queue.is_empty():
            node, level = queue.dequeue()
            height = max(height, level)
            if node.left is not None:
                queue.enqueue((node.left, level + 1))
            if node.right is not None:
                queue.enqueue((node.right, level + 1))
        return height
