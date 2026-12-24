"""Sample texts for a model that writes its thoughts before it answers, from those that texts.py makes for Qwen3:

    thoughts.py TEXTS.npz MODEL OUT.npz

The texts get the chat format of the model. A quarter of the training rows, and 8 more test rows, are questions with the thoughts and
the answers of DeepSeek-R1, from public data sets on huggingface.co. MODEL is the folder of DeepSeek-R1-0528-Qwen3-8B or of
Nemotron-Cascade-8B. Both share the ordinary tokens with Qwen3.
"""
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

START, END, NEXT = 151644, 151645, 151643  # of Qwen3: around a message, between texts
LINE, WHO = 198, {872: 'user', 77091: 'model', 8948: 'system'}
T, THOUGHTS = 1024, .25
tok, fs = AutoTokenizer.from_pretrained(sys.argv[2]), HfFileSystem()


def code(text):
    return tok(text, add_special_tokens=False)['input_ids']


class DeepSeek:
    SEED = 2
    NAMES = '<｜begin▁of▁sentence｜>', '<｜end▁of▁sentence｜>', '<｜User｜>', '<｜Assistant｜>'

    def __init__(self):
        self.begin, self.stop, self.user, self.model = (tok.convert_tokens_to_ids(x) for x in self.NAMES)

    def convert(self, t):
        out, i, who = [], 0, None
        while i < len(t):
            if t[i] == START:
                who = WHO.get(t[i + 1]) if i + 2 < len(t) else None
                out += dict(user=[self.user], model=[self.model]).get(who, [])
                i += 3
            elif t[i] == END:
                out += [self.stop] if who != 'user' else []
                i += 2 if i + 1 < len(t) and t[i + 1] == LINE else 1
            elif t[i] == NEXT:
                out += ([] if out and out[-1] == self.stop else [self.stop]) + [self.begin]
                i += 1
            else:
                out.append(t[i])
                i += 1
        return out

    def chat(self, ask, answer):
        return [self.begin, self.user] + code(ask) + [self.model] + code(answer) + [self.stop]


class Nemotron:
    """ChatML with a system prompt. The user's message ends with /think or /no_think."""
    SEED = 3

    def __init__(self):
        self.system = code('<|im_start|>system\nYou are a helpful and harmless assistant.<|im_end|>\n')
        self.quick, self.slow = code(' /no_think'), code(' /think')

    def convert(self, t):
        out, who = [], None
        for i, x in enumerate(t):
            if x == START:
                who = WHO.get(t[i + 1]) if i + 2 < len(t) else None
                if who == 'user' and i and t[i - 1] == NEXT:
                    out += self.system
            elif x == END and who == 'user':
                out += self.quick
            out.append(x)
        return out

    def chat(self, ask, answer):
        return self.system + code('<|im_start|>user\n') + code(ask) + self.slow + \
            code('<|im_end|>\n<|im_start|>assistant\n') + code(answer) + code('<|im_end|>\n') + [NEXT]


def pack(rows, style):
    flat = np.concatenate([np.array(style.convert(r.tolist()), 'i4') for r in rows])
    return flat[:len(flat) // T * T].reshape(-1, T)


def table(pattern, columns, which, skip):
    path = sorted(fs.glob('datasets/' + pattern))[which]
    with fs.open(path, block_size=1 << 20) as f:
        for b in pq.ParquetFile(f, buffer_size=1 << 18, pre_buffer=False).iter_batches(32, columns=columns):
            if skip >= len(b):
                skip -= len(b)
                continue
            yield from b.to_pylist()


def thoughts(which, skip):
    """Pairs of a question and what DeepSeek-R1 wrote: one about mathematics, two about science, puzzles and programs."""
    def mathematics():
        for r in table('open-r1/OpenR1-Math-220k/data/train-*', ['problem', 'generations'], which, skip):
            yield r['problem'], r['generations'][0]

    def mixed():
        for r in table('open-thoughts/OpenThoughts-114k/metadata/train-*',
                       ['problem', 'deepseek_reasoning', 'deepseek_solution'], which, skip):
            yield r['problem'], f"<think>\n{r['deepseek_reasoning'].strip()}\n</think>\n\n{r['deepseek_solution'].strip()}"

    a, b = mathematics(), mixed()
    while True:
        yield next(a)
        yield next(b)
        yield next(b)


def think(docs, count, style, rng):
    row = []
    while len(row) < count * T:
        t = style.chat(*next(docs))
        if len(t) > 1500:  # the beginning, the end or a part between them
            a = rng.choice([0, len(t) - 1500, rng.integers(len(t) - 1500)])
            t = t[a:a + 1500]
        row += t
    return np.array(row[:count * T], 'i4').reshape(count, T)


def main():
    start, data = time.time(), np.load(sys.argv[1])
    style = DeepSeek() if DeepSeek.NAMES[2] in tok.get_vocab() else Nemotron()
    rng = np.random.default_rng(style.SEED)
    names, test, new = data['names'], [], []
    for name in dict.fromkeys(names):
        rows = data['test'][names == name]
        rows = rows if name == 'mmlu' else pack(rows, style)
        test.append(rows)
        new += [name] * len(rows)
    test.append(think(thoughts(-1, 300), 8, style, rng))
    new += ['think'] * 8
    train = pack(data['train'], style)
    more = think(thoughts(1, 0), round(len(train) * THOUGHTS / 16) * 16, style, rng)
    train = np.concatenate([train[:len(data['train']) - len(more)], more])
    rng.shuffle(train)
    train = train[:len(train) // 16 * 16]
    print(train.shape, {n: new.count(n) for n in new}, f'{time.time() - start:.0f} s')
    for r in (*train[:3], test[0][0], test[-1][0]):
        print(repr(tok.decode(r[:150])))
    np.savez(sys.argv[3], train=train, test=np.concatenate(test), names=np.array(new))


if __name__ == '__main__':
    main()
