import warnings

import pytest

pypdf = pytest.importorskip('pypdf')

from Backend.portal.pdf_extractor import clean_text, extract_folder, extract_pages


def write_pdf(path, pages):
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>']
    kids = ' '.join(str(3 + 2 * number) + ' 0 R' for number in range(len(pages)))
    objects.append(('<< /Type /Pages /Kids [' + kids + '] /Count ' + str(len(pages)) + ' >>').encode())
    font_number = 3 + 2 * len(pages)
    for number, lines in enumerate(pages):
        page_number = 3 + 2 * number
        objects.append(('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents ' + str(page_number + 1)
                        + ' 0 R /Resources << /Font << /F1 ' + str(font_number) + ' 0 R >> >> >>').encode())
        stream = 'BT /F1 12 Tf 72 720 Td 14 TL ' + ' '.join('(' + line + ') Tj T*' for line in lines) + ' ET'
        data = stream.encode('latin-1')
        objects.append(b'<< /Length ' + str(len(data)).encode() + b' >>\nstream\n' + data + b'\nendstream')
    objects.append(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    out = b'%PDF-1.4\n'
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += (str(number) + ' 0 obj\n').encode() + body + b'\nendobj\n'
    xref_at = len(out)
    out += ('xref\n0 ' + str(len(objects) + 1) + '\n').encode() + b'0000000000 65535 f \n'
    for offset in offsets:
        out += ('%010d 00000 n \n' % offset).encode()
    out += ('trailer\n<< /Size ' + str(len(objects) + 1) + ' /Root 1 0 R >>\nstartxref\n'
            + str(xref_at) + '\n%%EOF\n').encode()
    with open(path, 'wb') as file:
        file.write(out)


def write_blank_pdf(path):
    writer = pypdf.PdfWriter()
    writer.add_blank_page(612, 792)
    with open(path, 'wb') as file:
        writer.write(file)


def test_text_and_page_numbers(tmp_path):
    path = str(tmp_path / 'thesis.pdf')
    write_pdf(path, [['Chapter one', 'starts here'], ['Second page text']])
    assert extract_pages(path) == [(1, 'Chapter one starts here'), (2, 'Second page text')]


def test_hyphenated_line_breaks_are_joined(tmp_path):
    path = str(tmp_path / 'thesis.pdf')
    write_pdf(path, [['An inter-', 'esting result']])
    assert extract_pages(path) == [(1, 'An interesting result')]


def test_empty_pages_are_skipped_but_numbers_are_kept(tmp_path):
    path = str(tmp_path / 'thesis.pdf')
    write_pdf(path, [['First page'], [''], ['Third page']])
    assert [number for number, text in extract_pages(path)] == [1, 3]


def test_pdf_without_text_gives_empty_list_and_a_warning(tmp_path):
    path = str(tmp_path / 'blank.pdf')
    write_blank_pdf(path)
    with pytest.warns(UserWarning):
        assert extract_pages(path) == []


def test_broken_file_is_a_value_error(tmp_path):
    path = tmp_path / 'broken.pdf'
    path.write_bytes(b'this is not a pdf at all')
    with pytest.raises(ValueError):
        extract_pages(str(path))


def test_zero_byte_file_is_a_value_error(tmp_path):
    path = tmp_path / 'zero.pdf'
    path.write_bytes(b'')
    with pytest.raises(ValueError):
        extract_pages(str(path))


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pages(str(tmp_path / 'nothing.pdf'))


def test_clean_text():
    assert clean_text('  many   spaces\n\nand\tlines ') == 'many spaces and lines'
    assert clean_text('the \ufb01nal \ufb02ow') == 'the final flow'
    assert clean_text('soft\xadhyphen') == 'softhyphen'
    assert clean_text('inter-\nesting') == 'interesting'
    assert clean_text('state-of-the-art') == 'state-of-the-art'
    assert clean_text('Wi-Fi\nand') == 'Wi-Fi and'
    assert clean_text('') == ''
    assert clean_text('   \n ') == ''


def test_long_document(tmp_path):
    path = str(tmp_path / 'long.pdf')
    write_pdf(path, [['Page number ' + str(number)] for number in range(1, 121)])
    pages = extract_pages(path)
    assert len(pages) == 120
    assert pages[119] == (120, 'Page number 120')


def test_folder_reports_what_failed(tmp_path):
    write_pdf(str(tmp_path / 'good.pdf'), [['Good text']])
    write_blank_pdf(str(tmp_path / 'blank.pdf'))
    (tmp_path / 'broken.pdf').write_bytes(b'garbage')
    (tmp_path / 'notes.txt').write_text('not a pdf')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        documents, failures = extract_folder(str(tmp_path))
    assert list(documents) == ['good.pdf']
    assert documents['good.pdf'] == [(1, 'Good text')]
    assert [name for name, reason in failures] == ['blank.pdf', 'broken.pdf']
    assert failures[0][1] == 'no text found'
