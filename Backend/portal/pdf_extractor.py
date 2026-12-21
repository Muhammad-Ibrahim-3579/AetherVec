import os
import re
import unicodedata
import warnings

from pypdf import PdfReader


def clean_text(text):
    text = unicodedata.normalize('NFKC', text)
    text = text.replace('\x00', ' ').replace('\xad', '')
    text = re.sub(r'([a-z])-[ \t]*\r?\n[ \t]*([a-z])', r'\1\2', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_pages(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'No such file: {path}')
    pages = []
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and reader.decrypt('') == 0:
            raise ValueError(f'{path} is password protected')
        for number, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ''
            except Exception:
                warnings.warn(f'Could not read page {number} of {path}')
                continue
            text = clean_text(raw)
            if text:
                pages.append((number, text))
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f'Could not read {path}: {error}') from error
    if not pages:
        warnings.warn(f'No text found in {path}, it may be empty or scanned')
    return pages


def extract_folder(folder):
    documents = {}
    failures = []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith('.pdf'):
            continue
        path = os.path.join(folder, name)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pages = extract_pages(path)
        except (ValueError, OSError) as error:
            failures.append((name, str(error)))
            continue
        if not pages:
            failures.append((name, 'no text found'))
            continue
        documents[name] = pages
    return documents, failures
