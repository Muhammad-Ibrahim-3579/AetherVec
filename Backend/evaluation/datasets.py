import random


def load_glove(path, limit=20000):
    words = []
    vectors = []
    dim = None
    with open(path, 'r', encoding='utf-8') as file:
        for line in file:
            parts = line.rstrip().split(' ')
            numbers = parts[1:]
            if len(numbers) == 0:
                continue
            if dim is None:
                dim = len(numbers)
            if len(numbers) != dim:
                continue
            words.append(parts[0])
            vectors.append([float(number) for number in numbers])
            if limit is not None and len(words) >= limit:
                break
    if len(words) == 0:
        raise ValueError('No vectors found in ' + str(path))
    return words, vectors


def split_base_queries(words, vectors, n_queries=200, seed=42):
    if n_queries < 0 or n_queries >= len(words):
        raise ValueError('n_queries must be between 0 and the number of items - 1')
    chooser = random.Random(seed)
    query_positions = set(chooser.sample(range(len(words)), n_queries))
    base_ids, base_vectors = [], []
    query_ids, query_vectors = [], []
    for position in range(len(words)):
        if position in query_positions:
            query_ids.append(words[position])
            query_vectors.append(vectors[position])
        else:
            base_ids.append(words[position])
            base_vectors.append(vectors[position])
    return (base_ids, base_vectors), (query_ids, query_vectors)


def load_base_set(path, limit=20000, n_queries=200, seed=42):
    words, vectors = load_glove(path, limit)
    base, queries = split_base_queries(words, vectors, n_queries, seed)
    return base


def load_query_set(path, limit=20000, n_queries=200, seed=42):
    words, vectors = load_glove(path, limit)
    base, queries = split_base_queries(words, vectors, n_queries, seed)
    return queries


def random_vectors(n, dim, seed=0):
    if n < 0 or dim < 1:
        raise ValueError('n must be 0 or more and dim must be at least 1')
    chooser = random.Random(seed)
    return [[chooser.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n)]
