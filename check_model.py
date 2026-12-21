import argparse
import os
import time

DEFAULT_MODEL = 'models/granite-small'

SENTENCES = [
    'Grid scale battery systems store energy for the power grid.',
    'Renewable energy storage can be done with large batteries.',
    'Computer vision can detect diseases in plant leaves.',
    'We use image recognition to find sick crops in the field.',
    'The students submitted their thesis before the deadline.',
    'A hash map finds an item by its key in constant time.',
    'The weather in Lahore is very hot in June.',
    'Binary search trees keep their keys in sorted order.',
    'She cooked rice and lentils for dinner.',
    'The football match ended with a late goal.',
]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def make_chunk(number):
    words = []
    position = 0
    while len(words) < 200:
        words.extend(SENTENCES[(number + position) % len(SENTENCES)].split())
        position += 1
    return ' '.join(words[:200])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', nargs='?', default=DEFAULT_MODEL)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()

    if args.model == DEFAULT_MODEL and not os.path.isdir(DEFAULT_MODEL):
        print(f'Folder {DEFAULT_MODEL} not found. Run python download.py first.')
        return

    if args.offline or os.path.isdir(args.model):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'

    from sentence_transformers import SentenceTransformer

    started = time.time()
    model = SentenceTransformer(args.model)
    print(f'Loaded {args.model} in {time.time() - started:.1f} seconds')
    print('Model vector size:', model.get_sentence_embedding_dimension())
    print('Model maximum length in tokens:', model.max_seq_length)

    vectors = model.encode(SENTENCES, normalize_embeddings=True).tolist()
    print(f'Embedded {len(vectors)} sentences, each vector has {len(vectors[0])} numbers')
    if len(vectors[0]) != 384:
        print('WARNING: expected 384 numbers per vector')

    print('Similar sentences (battery):', round(dot(vectors[0], vectors[1]), 3))
    print('Similar sentences (plants):', round(dot(vectors[2], vectors[3]), 3))
    print('Different sentences (battery vs plants):', round(dot(vectors[0], vectors[2]), 3))
    print('Different sentences (battery vs football):', round(dot(vectors[0], vectors[9]), 3))

    chunks = [make_chunk(number) for number in range(100)]
    longest = max(len(model.tokenizer(chunk)['input_ids']) for chunk in chunks)
    print('Longest 200 word chunk in tokens:', longest)

    started = time.time()
    model.encode(chunks, batch_size=16, normalize_embeddings=True)
    seconds = time.time() - started
    print(f'100 chunks took {seconds:.1f} seconds, {seconds / 100:.2f} seconds per chunk')
    print(f'3000 chunks would take about {seconds * 30 / 60:.1f} minutes')


if __name__ == '__main__':
    main()
