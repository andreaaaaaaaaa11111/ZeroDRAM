"""Samples for DeepSeek-R1-0528-Qwen3-8B from those for Qwen: the other chat format, and a quarter with the thoughts of
DeepSeek-R1. r1texts.py TEXTS.npz MODEL OUT.npz"""
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

START, END, NEXT = 151644, 151645, 151643  # of Qwen: around a message, between texts
USER, MODEL, BEGIN, STOP = 151669, 151670, 151643, 151645  # of DeepSeek
LINE, WHO = 198, {872: 'user', 77091: 'model', 8948: 'system'}
T, THOUGHTS = 1024, .25
tok, fs, rng = AutoTokenizer.from_pretrained(sys.argv[2]), HfFileSystem(), np.random.default_rng(2)
assert [tok.convert_tokens_to_ids(x) for x in ('<｜User｜>', '<｜Assistant｜>', '<｜begin▁of▁sentence｜>',
                                               '<｜end▁of▁sentence｜>')] == [USER, MODEL, BEGIN, STOP]


def convert(row):
    out, i, who, t = [], 0, None, row.tolist()
    while i < len(t):
        if t[i] == START:
            who = WHO.get(t[i + 1]) if i + 2 < len(t) else None
            out += dict(user=[USER], model=[MODEL]).get(who, [])
            i += 3
        elif t[i] == END:
            out += [STOP] if who != 'user' else []
            i += 2 if i + 1 < len(t) and t[i + 1] == LINE else 1
        elif t[i] == NEXT:
            out += ([] if out and out[-1] == STOP else [STOP]) + [BEGIN]
            i += 1
        else:
            out.append(t[i])
            i += 1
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
        t = [BEGIN, USER] + tok(ask, add_special_tokens=False)['input_ids'] + [MODEL] + \
            tok(answer, add_special_tokens=False)['input_ids'] + [STOP]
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
