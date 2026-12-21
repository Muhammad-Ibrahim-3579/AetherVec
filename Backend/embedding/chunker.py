def chunk_text(doc_id, pages, chunk_words=200, overlap=30):
    if type(chunk_words) is not int or chunk_words < 1:
        raise ValueError('chunk_words must be a positive whole number')
    if type(overlap) is not int or overlap < 0 or overlap >= chunk_words:
        raise ValueError('overlap must be 0 or more and smaller than chunk_words')

    step = chunk_words - overlap
    chunks = []
    for page_no, text in pages:
        if not text:
            continue
        words = text.split()
        if not words:
            continue
        start = 0
        while True:
            piece = words[start:start + chunk_words]
            chunks.append({
                'doc_id': doc_id,
                'chunk_no': len(chunks),
                'page': page_no,
                'text': ' '.join(piece),
            })
            if start + chunk_words >= len(words):
                break
            start += step
    return chunks
