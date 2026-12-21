import pytest

from Backend.engine.filters.id_index import IdIndex
from Backend.engine.record import VectorRecord


def make(doc_id, value=1.0):
    return VectorRecord.create(doc_id, [value, 0.0], {'year': 2023})


def test_add_and_get():
    index = IdIndex()
    record = make('a')
    index.add(record)
    assert index.get('a') is record
    assert index.contains('a')
    assert 'a' in index
    assert index.size() == 1
    assert len(index) == 1


def test_missing_id():
    index = IdIndex()
    assert index.get('nothing') is None
    assert index.contains('nothing') is False
    assert 'nothing' not in index


def test_duplicate_id_is_rejected_and_old_record_stays():
    index = IdIndex()
    first = make('a', 1.0)
    index.add(first)
    with pytest.raises(ValueError):
        index.add(make('a', 2.0))
    assert index.get('a') is first
    assert index.size() == 1


def test_remove():
    index = IdIndex()
    index.add(make('a'))
    index.add(make('b'))
    assert index.remove('a') is True
    assert index.remove('a') is False
    assert index.contains('a') is False
    assert index.size() == 1


def test_many_records_survive_resizing():
    index = IdIndex()
    for number in range(3000):
        index.add(make('chunk_' + str(number), float(number)))
    assert index.size() == 3000
    assert sorted(index.ids()) == sorted('chunk_' + str(number) for number in range(3000))
    assert index.get('chunk_2999').vector[0] == 2999.0
    assert len(index.all_records()) == 3000
