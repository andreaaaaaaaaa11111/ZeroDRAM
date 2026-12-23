"""Loss, divergence and agreement of weight files against the floating point model, through the real engine.

    quality.py OUT.jsonl TEACHER(.gguf|.onnx) TOKENS.npz MODEL.zdram ...

TOKENS: named arrays [texts, tokens], -1 after the end of a text. A beginning that several texts share counts once. One
JSON line per set and model: nll: loss in nats per token, dnll: minus that of the teacher, kl: divergence from the teacher, top1: share of positions
with the same best token, .._se: standard errors over the texts, .._minus_first: difference from the first model on the
same texts."""
import json
import struct
import sys

import numpy as np

import zerodram as zd
from common import append, known
from zerodram.convert import HEADER, need
from zerodram.teacher import Net, load, logprob


def table(m):
    """Scores per unit of the hidden state, [vocab, dim], in the order of the token numbers."""
    x = np.empty((m.vocab // 32, m.dim // 4, 32, 4), 'i2')
    token, scale = np.empty(m.vocab, '<u4'), np.empty(m.vocab, 'f')
    failed = m.dll.zd_unfold(m.h, -1, 0, x.ctypes.data) or m.dll.zd_names(m.h, token.ctypes.data, scale.ctypes.data)
    need(not failed, 'cannot read the table')
    q = x.transpose(0, 2, 1, 3).reshape(m.vocab, m.dim).astype('f')
    if m.kind == 'exact':
        with open(m.path, 'rb') as f:
            zero = struct.unpack(HEADER, f.read(struct.calcsize(HEADER)))[28]
        q += 128 - zero
    out = np.empty_like(q)
    out[token] = q * scale[:, None]
    return out


def states(m, ids, step=256):
    with m.session(len(ids)) as s:
        return np.concatenate([zd.run([(s, ids[i:i + step])])[0] for i in range(0, len(ids), step)])


def compare(teacher, models, tables, text, first):
    """Sums over the tokens of a text from the given one, [models, 5]: loss, loss of the teacher, divergence, equal best
    tokens, tokens."""
    x, y = text[:-1], text[1:]
    want, got = Net(teacher, len(x)).hidden(x[None]), [states(m, x) for m in models]
    out = np.zeros((len(models), 5))
    out[:, 4] = len(x) - first
    for i in range(first, len(x), 256):
        a, label = logprob(want[i:i + 256], teacher['table']), y[i:i + 256]
        at, share = np.arange(len(a)), np.exp(a)
        out[:, 1] -= a[at, label].sum()
        for row, h, t in zip(out, got, tables):
            b = logprob(h[i:i + 256], t)
            row[[0, 2, 3]] += -b[at, label].sum(), (share * (a - b)).sum(), (a.argmax(1) == b.argmax(1)).sum()
    return out


def main(out, source, tokens, *paths):
    teacher, sets, models = load(source), np.load(tokens), [zd.Model(p, 4) for p in paths]
    tables = [table(m) for m in models]
    for name in sets.files:
        texts = sets[name]
        r = np.array([compare(teacher, models, tables, t[t >= 0], n) for t, n in zip(texts, known(texts))])
        count = r[:, 0, 4]
        each = r / count[:, None, None]
        error = lambda v: round(float(v.std(ddof=1) / len(v)**.5), 4)
        for i, m in enumerate(models):
            loss, base, kl, same, _ = r[:, i].sum(0) / count.sum()
            line = dict(set=name, model=m.path.name, mb=round(m.bytes / 1e6, 1), tokens=int(count.sum()),
                        nll=round(loss, 4), dnll=round(loss - base, 4), dnll_se=error(each[:, i, 0] - each[:, i, 1]),
                        kl=round(kl, 4), kl_se=error(each[:, i, 2]), top1=round(same, 4))
            if i:
                first = r[:, 0].sum(0) / count.sum()
                line.update(kl_minus_first=round(kl - first[2], 4), its_se=error(each[:, i, 2] - each[:, 0, 2]),
                            nll_minus_first=round(loss - first[0], 4), that_se=error(each[:, i, 0] - each[:, 0, 0]))
            print(json.dumps(line), flush=True)
            append(out, [line])


if __name__ == '__main__':
    main(*sys.argv[1:])
