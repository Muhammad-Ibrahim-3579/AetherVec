import pytest

from Backend.embedding.chunker import chunk_text


def make_words(count, start=0):
    return ['w' + str(number) for number in range(start, start + count)]


def rebuild(chunks, overlap):
    words = []
    for position, chunk in enumerate(chunks):
        piece = chunk['text'].split()
        if position == 0:
            words.extend(piece)
        else:
            words.extend(piece[overlap:])
    return words


def test_short_page_gives_one_chunk():
    chunks = chunk_text('t1', [(1, ' '.join(make_words(50)))])
    assert len(chunks) == 1
    assert chunks[0] == {'doc_id': 't1', 'chunk_no': 0, 'page': 1, 'text': ' '.join(make_words(50))}


def test_exactly_one_full_chunk():
    chunks = chunk_text('t1', [(1, ' '.join(make_words(200)))])
    assert len(chunks) == 1


def test_one_extra_word_makes_a_second_chunk_with_overlap():
    words = make_words(201)
    chunks = chunk_text('t1', [(1, ' '.join(words))])
    assert len(chunks) == 2
    assert chunks[0]['text'].split() == words[:200]
    assert chunks[1]['text'].split() == words[170:201]


def test_empty_pages_give_no_chunks():
    assert chunk_text('t1', []) == []
    assert chunk_text('t1', [(1, ''), (2, '   \n  '), (3, None)]) == []


def test_no_text_is_lost_for_many_lengths():
    for length in [1, 29, 30, 31, 169, 170, 171, 199, 200, 201, 370, 371, 540, 1000, 2345]:
        words = make_words(length)
        chunks = chunk_text('t1', [(1, ' '.join(words))])
        assert rebuild(chunks, 30) == words, length


def test_no_text_is_lost_with_other_sizes():
    words = make_words(777)
    for chunk_words, overlap in [(10, 0), (10, 9), (50, 10), (200, 0), (1, 0)]:
        chunks = chunk_text('t1', [(1, ' '.join(words))], chunk_words, overlap)
        assert rebuild(chunks, overlap) == words, (chunk_words, overlap)


def test_no_chunk_is_longer_than_the_limit():
    chunks = chunk_text('t1', [(1, ' '.join(make_words(1234)))])
    assert max(len(chunk['text'].split()) for chunk in chunks) <= 200


def test_the_last_chunk_adds_new_words():
    for length in range(1, 800):
        chunks = chunk_text('t1', [(1, ' '.join(make_words(length)))])
        if len(chunks) > 1:
            assert len(chunks[-1]['text'].split()) > 30


def test_pages_and_numbering():
    pages = [(1, ' '.join(make_words(250))), (2, ''), (3, ' '.join(make_words(40, 1000))), (7, ' '.join(make_words(300, 2000)))]
    chunks = chunk_text('thesis_9', pages)
    assert [chunk['chunk_no'] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk['doc_id'] == 'thesis_9' for chunk in chunks)
    assert [chunk['page'] for chunk in chunks] == [1, 1, 3, 7, 7]
    page_three = [chunk for chunk in chunks if chunk['page'] == 3]
    assert page_three[0]['text'].split() == make_words(40, 1000)


def test_whitespace_and_newlines_are_cleaned():
    chunks = chunk_text('t1', [(1, 'one   two\nthree\t\tfour  ')])
    assert chunks[0]['text'] == 'one two three four'


def test_bad_settings_are_rejected():
    for chunk_words, overlap in [(0, 0), (-5, 0), (10, 10), (10, 11), (10, -1), (2.5, 0), (10, 1.5)]:
        with pytest.raises(ValueError):
            chunk_text('t1', [(1, 'a b c')], chunk_words, overlap)
