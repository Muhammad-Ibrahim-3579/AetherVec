import random

import pytest

from Backend.engine.structures.hash_map import HashMap


def test_put_and_get():
    table = HashMap()
    table.put('a', 1)
    table.put('b', 2)
    assert table.get('a') == 1
    assert table.get('b') == 2
    assert table.size() == 2


def test_missing_key_gives_default():
    table = HashMap()
    assert table.get('nothing') is None
    assert table.get('nothing', 'x') == 'x'
    assert table.contains('nothing') is False


def test_update_does_not_grow_size():
    table = HashMap()
    table.put('a', 1)
    table.put('a', 99)
    assert table.size() == 1
    assert table.get('a') == 99


def test_delete():
    table = HashMap()
    table.put('a', 1)
    table.put('b', 2)
    assert table.delete('a') is True
    assert table.contains('a') is False
    assert table.get('b') == 2
    assert table.size() == 1


def test_delete_missing_key_returns_false():
    table = HashMap()
    assert table.delete('nothing') is False


def test_everything_collides_with_capacity_one():
    table = HashMap(capacity=1)
    table.MAX_LOAD = 1000
    for number in range(50):
        table.put(number, number * 2)
    assert table.capacity == 1
    for number in range(50):
        assert table.get(number) == number * 2
    for number in range(0, 50, 2):
        assert table.delete(number) is True
    for number in range(50):
        assert table.contains(number) == (number % 2 == 1)


def test_delete_first_middle_and_last_of_a_chain():
    table = HashMap(capacity=1)
    table.MAX_LOAD = 1000
    for key in ['a', 'b', 'c', 'd']:
        table.put(key, key.upper())
    assert table.delete('d') is True
    assert table.delete('b') is True
    assert table.delete('a') is True
    assert table.keys() == ['c']


def test_resize_keeps_every_key():
    table = HashMap(capacity=2)
    for number in range(1000):
        table.put('key' + str(number), number)
    assert table.capacity > 2
    assert table.load_factor() <= HashMap.MAX_LOAD
    assert table.size() == 1000
    for number in range(1000):
        assert table.get('key' + str(number)) == number


def test_random_operations_match_python_dict():
    chooser = random.Random(7)
    table = HashMap()
    oracle = {}
    for step in range(10000):
        if chooser.random() < 0.5:
            key = chooser.choice([chooser.randint(0, 300), 'w' + str(chooser.randint(0, 300))])
        else:
            key = chooser.randint(0, 300)
        action = chooser.choice(['put', 'put', 'get', 'delete'])
        if action == 'put':
            table.put(key, step)
            oracle[key] = step
        elif action == 'get':
            assert table.get(key) == oracle.get(key)
        else:
            assert table.delete(key) == (key in oracle)
            oracle.pop(key, None)
        assert table.size() == len(oracle)
    assert sorted(table.items(), key=repr) == sorted(oracle.items(), key=repr)


def test_keys_values_items():
    table = HashMap()
    for number in range(20):
        table.put(number, number * number)
    assert sorted(table.keys()) == list(range(20))
    assert sorted(table.values()) == [n * n for n in range(20)]
    assert sorted(table.items()) == [(n, n * n) for n in range(20)]


def test_len_and_in():
    table = HashMap()
    table.put('x', 1)
    assert len(table) == 1
    assert 'x' in table
    assert 'y' not in table


def test_negative_integer_keys():
    table = HashMap()
    for number in range(-50, 50):
        table.put(number, number)
    for number in range(-50, 50):
        assert table.get(number) == number


def test_same_result_in_every_run_for_text_keys():
    first = HashMap(capacity=16)
    second = HashMap(capacity=16)
    assert first._hash('thesis_42') == second._hash('thesis_42')


def test_bad_capacity_is_rejected():
    for bad in [0, -3, 2.5, 'ten', None]:
        with pytest.raises(ValueError):
            HashMap(capacity=bad)
