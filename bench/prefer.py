"""What the option --prefer changes. Texts go through a model with experts one token at a time, first with the best experts, then
with those that are in memory.

    prefer.py OUT.jsonl MODEL [MEMORY] [--margins 0,0.5,1,1.5] [--tokens 600] [--text FILE ...]

MEMORY: limit in MB. divergence: Kullback-Leibler, in nats, from the probabilities of the next token with the best experts to those
with the option. loss: of the real next token. same_first: how often both have the same most probable token. Both skip the first
tokens, which only fill the memory. The margin 0 comes first and again at the end: its results must be the same."""
import argparse
import time
from pathlib import Path

import numpy as np

import zerodram as zd
from common import append, forget, machine

HOME = Path(__file__).resolve().parents[1]
BEFORE, WARM = 256, 40


def states(path, memory, margin, ids):
    forget(path)
    with zd.Model(path, memory=memory * 1e6, prefer=margin) as m, m.session(len(ids)) as s:
        s.append(ids[:BEFORE])
        for t in ids[BEFORE:BEFORE + WARM]:
            s.append([t])
        first, start = m.stats(), time.perf_counter()
        h = np.stack([s.append([t]) for t in ids[BEFORE + WARM:]])
        took, last = time.perf_counter() - start, m.stats()
    return h, 1000 * took / len(h), (last['experts_read'] - first['experts_read']) / len(h)


def logarithms(m, h):
    x = m.scores(h).astype('d')
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('model')
    p.add_argument('memory', type=float, nargs='?', default=4000)
    p.add_argument('--margins', default='0,0.5,1,1.5')
    p.add_argument('--tokens', type=int, default=600)
    p.add_argument('--text', nargs='+', default=[HOME / 'docs/architecture.md', HOME / 'src/scheduler.cpp'])
    o = p.parse_args()
    about, margins = machine(), [float(x) for x in o.margins.split(',')]
    with zd.Model(o.model) as whole:
        for text in map(Path, o.text):
            ids = whole.encode(text.read_text())[:BEFORE + WARM + o.tokens]
            runs = [(x, *states(o.model, o.memory, x, ids)) for x in [*margins, *([0] if margins[0] == 0 else [])]]
            best, lines = runs[0][1], []
            for margin, h, ms, read in runs:
                sums = np.zeros(3)
                for i in range(0, len(h), 16):
                    a, b, at = logarithms(whole, best[i:i + 16]), logarithms(whole, h[i:i + 16]), np.arange(len(h[i:i + 16]))
                    known = [(r, ids[BEFORE + WARM + i + r + 1]) for r in at if BEFORE + WARM + i + r + 1 < len(ids)]
                    sums += (np.exp(a) * (a - b)).sum(), -sum(b[r, t] for r, t in known), (a.argmax(1) == b.argmax(1)).sum()
                n, sums = len(h), sums.tolist()
                line = dict(about, model=Path(o.model).name, limit_mb=o.memory, text=text.name, tokens=n, margin=margin,
                            divergence=round(sums[0] / n, 5), loss=round(sums[1] / (n - 1), 5), same_first=round(sums[2] / n, 4),
                            token_ms=round(ms, 2), experts_read=round(read, 1), same_bits=bool((h == best).all()))
                lines.append(line)
                print({k: line[k] for k in ('text', 'margin', 'divergence', 'loss', 'same_first', 'token_ms', 'experts_read',
                                            'same_bits')}, flush=True)
            append(o.out, lines)


if __name__ == '__main__':
    main()
