class _Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.next: "_Node | None" = None


class HashMap:
    MAX_LOAD = 0.75

    def __init__(self, capacity=8):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Capacity must be a positive whole number')
        self.capacity = capacity
        self.count = 0
        self.buckets: list[_Node | None] = [None] * capacity

    def _hash(self, key):
        if type(key) is int:
            return key % self.capacity
        text = key if type(key) is str else str(key)
        value = 0
        for letter in text:
            value = (value * 31 + ord(letter)) % 1000000007
        return value % self.capacity

    def _find(self, key):
        node = self.buckets[self._hash(key)]
        while node is not None:
            if node.key == key:
                return node
            node = node.next
        return None

    def put(self, key, value):
        node = self._find(key)
        if node is not None:
            node.value = value
            return
        index = self._hash(key)
        new_node = _Node(key, value)
        new_node.next = self.buckets[index]
        self.buckets[index] = new_node
        self.count += 1
        if self.load_factor() > self.MAX_LOAD:
            self._resize(self.capacity * 2)

    def get(self, key, default=None):
        node = self._find(key)
        if node is None:
            return default
        return node.value

    def delete(self, key):
        index = self._hash(key)
        previous = None
        node = self.buckets[index]
        while node is not None:
            if node.key == key:
                if previous is None:
                    self.buckets[index] = node.next
                else:
                    previous.next = node.next
                self.count -= 1
                return True
            previous = node
            node = node.next
        return False

    def contains(self, key):
        return self._find(key) is not None

    def size(self):
        return self.count

    def load_factor(self):
        return self.count / self.capacity

    def keys(self):
        return [key for key, value in self.items()]

    def values(self):
        return [value for key, value in self.items()]

    def items(self):
        result = []
        for head in self.buckets:
            node = head
            while node is not None:
                result.append((node.key, node.value))
                node = node.next
        return result

    def _resize(self, new_capacity):
        old_buckets = self.buckets
        self.capacity = new_capacity
        self.buckets = [None] * new_capacity
        for head in old_buckets:
            node = head
            while node is not None:
                next_node = node.next
                index = self._hash(node.key)
                node.next = self.buckets[index]
                self.buckets[index] = node
                node = next_node

    def __len__(self):
        return self.count

    def __contains__(self, key):
        return self.contains(key)
