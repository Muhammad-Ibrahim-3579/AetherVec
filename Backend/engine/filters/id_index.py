from Backend.engine.structures.hash_map import HashMap


class IdIndex:
    def __init__(self):
        self.records = HashMap()

    def add(self, record):
        if self.records.contains(record.doc_id):
            raise ValueError(f'duplicate doc_id: {record.doc_id!r}')
        self.records.put(record.doc_id, record)

    def get(self, doc_id):
        return self.records.get(doc_id)

    def contains(self, doc_id):
        return self.records.contains(doc_id)

    def remove(self, doc_id):
        return self.records.delete(doc_id)

    def size(self):
        return self.records.size()

    def ids(self):
        return self.records.keys()

    def all_records(self):
        return self.records.values()

    def __len__(self):
        return self.records.size()

    def __contains__(self, doc_id):
        return self.records.contains(doc_id)
