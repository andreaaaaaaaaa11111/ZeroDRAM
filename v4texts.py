"""Samples for DeepSeek-V4 from those for DeepSeek-R1-0528-Qwen3-8B: other tokens, a slightly different chat format.
v4texts.py R1.npz R1MODEL V4MODEL OUT.npz"""
import sys
import time

import numpy as np
from transformers import AutoTokenizer

T = 1024
old, new = (AutoTokenizer.from_pretrained(x) for x in sys.argv[2:4])
NAMES = '<｜begin▁of▁sentence｜>', '<｜end▁of▁sentence｜>', '<think>', '</think>', '<｜User｜>', '<｜Assistant｜>'
OLD, NEW = ([t.convert_tokens_to_ids(x) for x in NAMES] for t in (old, new))
print(OLD, NEW)
BEGIN, END, THINK, DONE, USER, MODEL = range(6)
start, data = time.time(), np.load(sys.argv[1])


def pieces(row):
    """[(special token or -1, tokens after it)]"""
    out, now = [], [-1, []]
    for t in row.tolist():
        if t in OLD:
            out.append(now)
            now = [OLD.index(t), []]
        else:
            now[1].append(t)
    return out + [now]


def convert(rows):
    parts = [p for r in rows for p in pieces(r)]
    texts = old.batch_decode([p[1] for p in parts], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    for k, (mark, _) in enumerate(parts):
        if mark in (THINK, DONE):
            texts[k] = texts[k].lstrip('\n')
        if k + 1 < len(parts) and parts[k + 1][0] == DONE:
            texts[k] = texts[k].rstrip('\n')
    codes = new([t if t else ' ' for t in texts], add_special_tokens=False)['input_ids']
    out = []
    for k, (mark, _) in enumerate(parts):
        if mark >= 0:
            out.append(NEW[mark])
        if mark == MODEL and not (not texts[k] and k + 1 < len(parts) and parts[k + 1][0] == THINK):
            out.append(NEW[DONE])
        if texts[k]:
            out += codes[k]
    out = np.array(out, 'i4')
    return out[:len(out) // T * T].reshape(-1, T)


names, test, kinds = data['names'], [], []
for name in dict.fromkeys(names):
    rows = convert(data['test'][names == name])
    test.append(rows)
    kinds += [name] * len(rows)
train = np.concatenate([convert(data['train'][a:a + 16]) for a in range(0, len(data['train']), 16)])
np.random.default_rng(3).shuffle(train)
train = train[:len(train) // 16 * 16]
print(train.shape, {n: kinds.count(n) for n in kinds}, f'{time.time() - start:.0f} s')
for r in (*train[:3], test[0][0], test[-2][0], test[-1][0]):
    print(repr(new.decode(r[:130])))
np.savez(sys.argv[4], train=train, test=np.concatenate(test), names=np.array(kinds))
