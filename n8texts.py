"""Samples for Nemotron-Cascade-8B from those for Qwen: its chat format, and a quarter with the thoughts of DeepSeek-R1.
n8texts.py TEXTS.npz MODEL OUT.npz"""
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

START, END, NEXT = 151644, 151645, 151643  # around a message, between texts
LINE, WHO = 198, {872: 'user', 77091: 'model', 8948: 'system'}
T, THOUGHTS = 1024, .25
tok, fs, rng = AutoTokenizer.from_pretrained(sys.argv[2]), HfFileSystem(), np.random.default_rng(3)
code = lambda x: tok(x, add_special_tokens=False)['input_ids']
SYSTEM = code('<|im_start|>system\nYou are a helpful and harmless assistant.<|im_end|>\n')
QUICK, SLOW = code(' /no_think'), code(' /think')


def convert(row):
    out, who, t = [], None, row.tolist()
    for i, x in enumerate(t):
        if x == START:
            who = WHO.get(t[i + 1]) if i + 2 < len(t) else None
            if who == 'user' and i and t[i - 1] == NEXT:
                out += SYSTEM
        elif x == END and who == 'user':
            out += QUICK
        out.append(x)
    return out


def pack(rows):
    flat = np.concatenate([np.array(convert(r), 'i4') for r in rows])
    return flat[:len(flat) // T * T].reshape(-1, T)


def table(pattern, columns, which=0, skip=0):
    path = sorted(fs.glob('datasets/' + pattern))[which]
    with fs.open(path, block_size=1 << 20) as f:
        for b in pq.ParquetFile(f, buffer_size=1 << 18, pre_buffer=False).iter_batches(32, columns=columns):
            if skip >= len(b):
                skip -= len(b)
                continue
            yield from b.to_pylist()


def thoughts(which, skip):
    def mathematics():
        for r in table('open-r1/OpenR1-Math-220k/data/train-*', ['problem', 'generations'], which, skip):
            yield r['problem'], r['generations'][0]

    def mixed():
        for r in table('open-thoughts/OpenThoughts-114k/metadata/train-*',
                       ['problem', 'deepseek_reasoning', 'deepseek_solution'], which, skip):
            yield r['problem'], '<think>\n' + r['deepseek_reasoning'].strip() + '\n</think>\n\n' + r['deepseek_solution'].strip()

    a, b = mathematics(), mixed()
    while True:
        yield next(a)
        yield next(b)
        yield next(b)


def think(docs, count):
    buf = []
    while len(buf) < count * T:
        ask, answer = next(docs)
        t = SYSTEM + code('<|im_start|>user\n') + code(ask) + SLOW + code('<|im_end|>\n<|im_start|>assistant\n') + \
            code(answer) + code('<|im_end|>\n') + [NEXT]
        if len(t) > 1500:  # the beginning, the end or a part between them
            a = rng.choice([0, len(t) - 1500, rng.integers(len(t) - 1500)])
            t = t[a:a + 1500]
        buf += t
    return np.array(buf[:count * T], 'i4').reshape(count, T)


start, data = time.time(), np.load(sys.argv[1])
names, test, new = data['names'], [], []
for name in dict.fromkeys(names):
    rows = data['test'][names == name]
    rows = rows if name == 'mmlu' else pack(rows)
    test.append(rows)
    new += [name] * len(rows)
test.append(think(thoughts(-1, 300), 8))
new += ['think'] * 8
train = pack(data['train'])
more = think(thoughts(1, 0), round(len(train) * THOUGHTS / 16) * 16)
train = np.concatenate([train[:len(data['train']) - len(more)], more])
rng.shuffle(train)
train = train[:len(train) // 16 * 16]
print(train.shape, {n: new.count(n) for n in new}, f'{time.time() - start:.0f} s')
for r in (*train[:3], test[0][0], test[-1][0]):
    print(repr(tok.decode(r[:150])))
np.savez(sys.argv[3], train=train, test=np.concatenate(test), names=np.array(new))
