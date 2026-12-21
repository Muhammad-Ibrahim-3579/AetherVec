import random

import pytest

from Backend.engine.filters.metadata_index import MetadataIndex
from Backend.engine.validation import validate_allowed

DEPARTMENTS = ['CS', 'EE', 'Physics', 'Maths']


def build(count=1000, seed=5):
    chooser = random.Random(seed)
    index = MetadataIndex()
    rows = {}
    for number in range(count):
        doc_id = 'chunk' + str(number)
        metadata = {'thesis_id': 't' + str(number // 10), 'chunk_no': number % 10, 'page': 1,
                    'year': chooser.randint(2016, 2025), 'department': chooser.choice(DEPARTMENTS)}
        rows[doc_id] = metadata
        index.add(doc_id, metadata)
    return index, rows


def expected(rows, department=None, low=None, high=None):
    found = set()
    for doc_id, metadata in rows.items():
        if department is not None and metadata['department'] != department:
            continue
        if low is not None and metadata['year'] < low:
            continue
        if high is not None and metadata['year'] > high:
            continue
        found.add(doc_id)
    return found


def test_department_filter():
    index, rows = build()
    assert index.ids_where({'department': 'CS'}) == expected(rows, department='CS')


def test_year_filters():
    index, rows = build()
    assert index.ids_where({'year': {'gte': 2022}}) == expected(rows, low=2022)
    assert index.ids_where({'year': {'lte': 2018}}) == expected(rows, high=2018)
    assert index.ids_where({'year': {'gte': 2019, 'lte': 2021}}) == expected(rows, low=2019, high=2021)
    assert index.ids_where({'year': {'eq': 2020}}) == expected(rows, low=2020, high=2020)
    assert index.ids_where({'year': 2020}) == expected(rows, low=2020, high=2020)


def test_department_and_year_together():
    index, rows = build()
    result = index.ids_where({'department': 'EE', 'year': {'gte': 2022}})
    assert result == expected(rows, department='EE', low=2022)
    assert len(result) > 0


def test_nothing_matches():
    index, rows = build()
    assert index.ids_where({'department': 'Law'}) == set()
    assert index.ids_where({'year': {'gte': 2100}}) == set()
    assert index.ids_where({'department': 'CS', 'year': {'gte': 2100}}) == set()
    assert index.ids_where({'year': {'gte': 2025, 'lte': 2016}}) == set()


def test_no_filter_means_none():
    index, rows = build(50)
    assert index.ids_where(None) is None
    assert index.ids_where({}) is None


def test_result_is_a_set_the_engine_accepts():
    index, rows = build(50)
    allowed = index.ids_where({'department': 'CS'})
    assert isinstance(allowed, set)
    assert validate_allowed(allowed) is allowed
    assert validate_allowed(index.ids_where(None)) is None


def test_changing_the_result_does_not_change_the_index():
    index, rows = build(100)
    first = index.ids_where({'department': 'CS'})
    first.clear()
    assert index.ids_where({'department': 'CS'}) == expected(rows, department='CS')


def test_items_with_missing_fields_are_skipped_by_that_filter():
    index = MetadataIndex()
    index.add('a', {'year': 2023, 'department': 'CS'})
    index.add('b', {'department': 'CS'})
    index.add('c', {'year': 2024})
    index.add('d', {})
    index.add('e', {'year': None, 'department': None})
    assert index.ids_where({'department': 'CS'}) == {'a', 'b'}
    assert index.ids_where({'year': {'gte': 2000}}) == {'a', 'c'}
    assert index.ids_where({'department': 'CS', 'year': {'gte': 2000}}) == {'a'}


def test_bad_metadata_is_rejected_and_changes_nothing():
    index = MetadataIndex()
    index.add('a', {'year': 2023, 'department': 'CS'})
    for bad in [{'year': '2022', 'department': 'CS'}, {'year': True}, {'department': ['CS']},
                {'department': 3.5}, 'not a dict', None]:
        with pytest.raises((ValueError, TypeError)):
            index.add('z', bad)
    assert index.ids_where({'department': 'CS'}) == {'a'}
    assert index.ids_where({'year': {'gte': 0}}) == {'a'}


def test_bad_filters_are_rejected():
    index, rows = build(20)
    with pytest.raises(ValueError):
        index.ids_where({'author': 'Ali'})
    with pytest.raises(ValueError):
        index.ids_where({'year': {'gt': 2020}})
    with pytest.raises(ValueError):
        index.ids_where({'year': {'gte': '2020'}})
    with pytest.raises(ValueError):
        index.ids_where({'year': {}})
    with pytest.raises(ValueError):
        index.ids_where({'year': 'recent'})
    with pytest.raises(ValueError):
        index.ids_where({'department': ['CS', 'EE']})
    with pytest.raises(TypeError):
        index.ids_where('department')


def test_a_bad_condition_is_reported_even_if_another_one_matches_nothing():
    index, rows = build(20)
    with pytest.raises(ValueError):
        index.ids_where({'department': 'Law', 'year': {'gt': 2020}})


def test_department_names_must_match_exactly():
    index = MetadataIndex()
    index.add('a', {'department': 'CS'})
    assert index.ids_where({'department': 'cs'}) == set()


def test_other_field_names_can_be_configured():
    index = MetadataIndex(equality_fields=('author',), range_fields=('page',))
    index.add('a', {'author': 'Ali', 'page': 3})
    index.add('b', {'author': 'Sara', 'page': 9})
    assert index.ids_where({'author': 'Ali'}) == {'a'}
    assert index.ids_where({'page': {'gte': 5}}) == {'b'}
    with pytest.raises(ValueError):
        index.ids_where({'year': 2020})
