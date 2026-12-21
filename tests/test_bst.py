import random

from Backend.engine.structures.bst import BST


def test_empty_tree():
    tree = BST()
    assert tree.find(2020) == []
    assert tree.range_query() == []
    assert tree.range_query(2000, 2030) == []
    assert tree.keys() == []
    assert tree.size() == 0
    assert tree.height() == 0


def test_insert_and_find():
    tree = BST()
    tree.insert(2022, 'a')
    tree.insert(2019, 'b')
    tree.insert(2022, 'c')
    assert tree.find(2022) == ['a', 'c']
    assert tree.find(2019) == ['b']
    assert tree.find(2000) == []
    assert tree.size() == 3


def test_find_returns_a_copy():
    tree = BST()
    tree.insert(2022, 'a')
    tree.find(2022).append('hacked')
    assert tree.find(2022) == ['a']


def test_keys_are_sorted():
    tree = BST()
    for year in [2020, 2015, 2024, 2018, 2022, 2015, 2030]:
        tree.insert(year, 'x')
    assert tree.keys() == [2015, 2018, 2020, 2022, 2024, 2030]


def test_range_query_cases():
    tree = BST()
    for year in range(2015, 2025):
        tree.insert(year, 'id' + str(year))
    assert tree.range_query(2022, 2024) == ['id2022', 'id2023', 'id2024']
    assert tree.range_query(2022, None) == ['id2022', 'id2023', 'id2024']
    assert tree.range_query(None, 2016) == ['id2015', 'id2016']
    assert tree.range_query(2020, 2020) == ['id2020']
    assert tree.range_query(2030, 2040) == []
    assert tree.range_query(1990, 2000) == []
    assert tree.range_query(2023, 2019) == []
    assert len(tree.range_query()) == 10


def test_range_query_matches_a_plain_loop_on_random_data():
    chooser = random.Random(11)
    tree = BST()
    items = []
    for number in range(2000):
        year = chooser.randint(2000, 2030)
        items.append((year, 'd' + str(number)))
        tree.insert(year, 'd' + str(number))
    for turn in range(300):
        low = chooser.choice([None, chooser.randint(1995, 2035)])
        high = chooser.choice([None, chooser.randint(1995, 2035)])
        expected = sorted(doc for year, doc in items
                          if (low is None or year >= low) and (high is None or year <= high))
        assert sorted(tree.range_query(low, high)) == expected


def test_range_query_comes_out_in_year_order():
    chooser = random.Random(3)
    tree = BST()
    years = {}
    for number in range(500):
        year = chooser.randint(2000, 2040)
        years['d' + str(number)] = year
        tree.insert(year, 'd' + str(number))
    result_years = [years[doc] for doc in tree.range_query(2005, 2035)]
    assert result_years == sorted(result_years)


def test_sorted_inserts_do_not_crash_the_stack():
    tree = BST()
    for year in range(5000):
        tree.insert(year, 'd' + str(year))
    assert tree.height() == 5000
    assert len(tree.range_query(100, 4900)) == 4801
    assert len(tree.keys()) == 5000


def test_height_with_few_distinct_years():
    tree = BST()
    for number in range(1000):
        tree.insert(2015 + number % 10, 'd' + str(number))
    assert tree.height() <= 10
    assert tree.size() == 1000
