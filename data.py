"""Texts for calibration and for tests, as token arrays. python data.py MODEL OUT [rows] [length]

Every source gives some documents to the calibration set and other, later ones to the test set. Files are read in
small pieces, so little memory is needed."""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

model, out = sys.argv[1:3]
rows, length = ([int(x) for x in sys.argv[3:5] if x.isdigit()] + [512, 1024])[:2]
tok = AutoTokenizer.from_pretrained(model)
END = tok.convert_tokens_to_ids('<|endoftext|>')
fs = HfFileSystem()


def table_of(pattern, columns, which=0, skip=0):
    """Rows of a parquet file that matches."""
    path = sorted(fs.glob('datasets/' + pattern))[which]
    with fs.open(path, block_size=1 << 20) as f:
        for b in pq.ParquetFile(f, buffer_size=1 << 18, pre_buffer=False).iter_batches(32, columns=columns):
            if skip >= len(b):
                skip -= len(b)
                continue
            yield from b.to_pylist()


table = table_of


def lines(pattern):
    path = sorted(fs.glob('datasets/' + pattern))[0]
    with fs.open(path, block_size=1 << 20) as f:
        for line in f:
            yield json.loads(line)


def chat(messages):
    return tok.apply_chat_template([dict(role=m['role'], content=m['content']) for m in messages], tokenize=False)


def pair(question, answer):
    return chat([dict(role='user', content=question), dict(role='assistant', content=answer)])


def aya():
    for r in table('CohereLabs/aya_dataset/data/train-*', ['inputs', 'targets']):
        yield pair(r['inputs'], r['targets'])


def code(skip=0):
    for i, r in enumerate(lines('m-a-p/CodeFeedback-Filtered-Instruction/*.jsonl')):
        if i >= skip:
            yield pair(r['query'], r['answer'])


def wiki(languages):
    parts = [table(f'wikimedia/wikipedia/20231101.{x}/train-*', ['text']) for x in languages]
    while True:
        for p in parts:
            yield next(p)['text'][:3000]


CHAT = 'HuggingFaceH4/ultrachat_200k/data/train_sft-*'
MATH = 'AI-MO/NuminaMath-CoT/data/train-*'
# name: documents, share of the calibration rows
SOURCES = dict(
    chat=(lambda: (chat(r['messages']) for r in table(CHAT, ['messages'])), .24),
    world=(aya, .10),
    code=(code, .16),
    math=(lambda: (chat(r['messages']) for r in table(MATH, ['messages'])), .10),
    web=(lambda: (r['text'][:6000] for r in table('HuggingFaceFW/fineweb-edu/data/CC-MAIN-2024-10/*', ['text'])), .20),
    wiki=(lambda: wiki(['it', 'es', 'fr', 'de', 'pt', 'ru', 'zh', 'ja', 'ar', 'ko', 'pl', 'tr', 'vi', 'nl', 'hi', 'uk']),
          .20))


def pack(docs, count):
    """count rows of `length` tokens, documents one after the other."""
    need, buf = count * length, []
    while len(buf) < need:
        text = next(docs)
        if text and len(text) >= 50:
            buf += tok(text, add_special_tokens=False)['input_ids'][:3000] + [END]
    return np.array(buf[:need], 'i4').reshape(count, length)


if __name__ == '__main__':
    train, test, names = [], [], []
    for name, (make, share) in SOURCES.items():
        docs = make()
        a = pack(docs, max(1, round(rows * share)))
        b = pack(docs, 8)
        train.append(a)
        test.append(b)
        names += [name] * len(b)
        print(name, a.shape, b.shape, repr(tok.decode(b[0, :40])), flush=True)
    train = np.concatenate(train)
    np.random.default_rng(0).shuffle(train)
    np.savez(out, train=train, test=np.concatenate(test), names=np.array(names))
    print('saved', train.shape, flush=True)
