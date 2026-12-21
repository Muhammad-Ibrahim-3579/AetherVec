import pytest

from Backend.evaluation.datasets import (load_base_set, load_glove, load_query_set,
                                 random_vectors, split_base_queries)


@pytest.fixture
def glove_file(tmp_path):
    path = tmp_path / 'glove.6B.50d.txt'
    lines = []
    for number in range(300):
        numbers = ' '.join(str(round(number * 0.01 + position * 0.001, 4)) for position in range(50))
        lines.append('word' + str(number) + ' ' + numbers)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def test_load_glove_reads_the_limit(glove_file):
    words, vectors = load_glove(glove_file, limit=120)
    assert len(words) == 120 and len(vectors) == 120
    assert words[0] == 'word0'
    assert all(len(vector) == 50 for vector in vectors)
    assert isinstance(vectors[0][0], float)


def test_load_glove_without_limit_reads_everything(glove_file):
    words, vectors = load_glove(glove_file, limit=None)
    assert len(words) == 300


def test_load_glove_skips_broken_lines(tmp_path):
    path = tmp_path / 'broken.txt'
    path.write_text('a 1 2 3\nb 4 5\n\nc 7 8 9\n', encoding='utf-8')
    words, vectors = load_glove(str(path))
    assert words == ['a', 'c']
    assert vectors == [[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]]


def test_load_glove_empty_file_is_an_error(tmp_path):
    path = tmp_path / 'empty.txt'
    path.write_text('', encoding='utf-8')
    with pytest.raises(ValueError):
        load_glove(str(path))


def test_split_has_no_overlap_and_keeps_everything(glove_file):
    words, vectors = load_glove(glove_file, limit=None)
    (base_ids, base_vectors), (query_ids, query_vectors) = split_base_queries(words, vectors, 40, seed=1)
    assert len(query_ids) == 40 and len(base_ids) == 260
    assert set(base_ids).isdisjoint(set(query_ids))
    assert set(base_ids) | set(query_ids) == set(words)
    assert len(base_vectors) == len(base_ids) and len(query_vectors) == len(query_ids)


def test_split_keeps_each_vector_with_its_word(glove_file):
    words, vectors = load_glove(glove_file, limit=None)
    lookup = dict(zip(words, vectors))
    (base_ids, base_vectors), (query_ids, query_vectors) = split_base_queries(words, vectors, 40, seed=1)
    for word, vector in list(zip(base_ids, base_vectors)) + list(zip(query_ids, query_vectors)):
        assert lookup[word] == vector


def test_same_seed_same_split_and_different_seed_differs(glove_file):
    first = load_query_set(glove_file, limit=None, n_queries=30, seed=5)
    again = load_query_set(glove_file, limit=None, n_queries=30, seed=5)
    other = load_query_set(glove_file, limit=None, n_queries=30, seed=6)
    assert first == again
    assert first[0] != other[0]


def test_base_and_query_loaders_agree(glove_file):
    base_ids, base_vectors = load_base_set(glove_file, limit=200, n_queries=20, seed=3)
    query_ids, query_vectors = load_query_set(glove_file, limit=200, n_queries=20, seed=3)
    assert len(base_ids) == 180 and len(query_ids) == 20
    assert set(base_ids).isdisjoint(set(query_ids))


def test_too_many_queries_is_an_error(glove_file):
    words, vectors = load_glove(glove_file, limit=10)
    with pytest.raises(ValueError):
        split_base_queries(words, vectors, 10)


def test_random_vectors_shape_and_repeatability():
    first = random_vectors(100, 8, seed=3)
    again = random_vectors(100, 8, seed=3)
    other = random_vectors(100, 8, seed=4)
    assert len(first) == 100 and all(len(vector) == 8 for vector in first)
    assert first == again
    assert first != other
    assert random_vectors(0, 8) == []


def test_random_vectors_bad_input():
    with pytest.raises(ValueError):
        random_vectors(5, 0)
    with pytest.raises(ValueError):
        random_vectors(-1, 8)
