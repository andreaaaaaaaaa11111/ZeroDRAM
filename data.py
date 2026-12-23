"""Texts for calibration and for tests, as token arrays. python data.py MODEL OUT [rows] [length]

Every source gives some documents to the calibration set and other, later ones to the test set."""
import itertools
import sys

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

model, out = sys.argv[1:3]
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 512
length = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
tok = AutoTokenizer.from_pretrained(model)
END = tok.convert_tokens_to_ids('<|endoftext|>')


def stream(name, config=None, split='train'):
    return iter(load_dataset(name, config, split=split, streaming=True))


def chat(messages):
    return tok.apply_chat_template(messages, tokenize=False) if messages else ''


def aya():
    for r in stream('CohereLabs/aya_dataset'):
        yield chat([dict(role='user', content=r['inputs']), dict(role='assistant', content=r['targets'])])


def code():
    for r in stream('m-a-p/CodeFeedback-Filtered-Instruction'):
        yield chat([dict(role='user', content=r['query']), dict(role='assistant', content=r['answer'])])


def wiki(languages):
    parts = [stream('wikimedia/wikipedia', f'20231101.{x}') for x in languages]
    for p in itertools.cycle(parts):
        yield next(p)['text'][:3000]


# name: documents, share of the calibration rows
SOURCES = dict(
    chat=(lambda: (chat(r['messages']) for r in stream('HuggingFaceH4/ultrachat_200k', split='train_sft')), .24),
    world=(aya, .10),
    code=(code, .16),
    math=(lambda: (chat(r['messages']) for r in stream('AI-MO/NuminaMath-CoT')), .10),
    web=(lambda: (r['text'][:6000] for r in stream('HuggingFaceFW/fineweb-edu', 'CC-MAIN-2024-10')), .20),
    wiki=(lambda: wiki(['it', 'es', 'fr', 'de', 'pt', 'ru', 'zh', 'ja', 'ar', 'ko', 'pl', 'tr', 'vi', 'nl', 'hi', 'uk']), .20))


def pack(docs, count):
    """count rows of `length` tokens, documents one after the other."""
    have, need, buf = [], count * length, []
    while len(buf) < need:
        text = next(docs)
        if not text or len(text) < 50:
            continue
        ids = tok(text, add_special_tokens=False)['input_ids']
        buf += ids[:3000] + [END]
    return np.array(buf[:need], 'i4').reshape(count, length)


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
