"""Timings through the library: prompts, single tokens, several sessions in one pass, and the selection of the next
token.

    engine.py OUT.jsonl ROUNDS MODEL[,MEMORY[,THREADS]] ...

MEMORY: limit in MB, 0 for none. THREADS: 0 for the choice of the library. The result has medians and ranges in
milliseconds. All models take turns in every round."""
import sys
import time
from pathlib import Path

import numpy as np

import zerodram as zd
from common import append, machine, middle, turns

PROMPTS = 32, 128, 512, 1024, 2048
POSITIONS = 32, 330, 1024
TOGETHER = 2, 4, 8, 16, 32


def timed(f):
    t = time.perf_counter()
    r = f()
    return (time.perf_counter() - t) * 1e3, r


def measure(m, ids, add):
    for n in PROMPTS:
        with m.session(n) as s:
            add('prompt', n, timed(lambda: s.append(ids[:n]))[0])
    for n in POSITIONS:
        with m.session(n + 40) as s:
            s.append(ids[:n])
            for t in ids[:12]:
                ms, h = timed(lambda: s.append([t]))
                add('token', n, ms)
                add('selection', 1, timed(lambda: m.select(h))[0])
    for n in TOGETHER:
        sessions = [m.session(160) for _ in range(n)]
        for i, s in enumerate(sessions):
            s.append(ids[i:i + 128])
        for t in ids[:5]:
            ms, h = timed(lambda: zd.run([(s, [t]) for s in sessions]))
            add('sessions', n, ms)
            add('selection', n, timed(lambda: m.select(np.concatenate(h)))[0])
        for s in sessions:
            s.close()


def main(out, rounds, *configs):
    first, runs, models = machine(), {}, {}
    for c in configs:
        path, memory, threads = (c.split(',') + ['0', '0'][c.count(','):])[:3]
        models[Path(path).stem, float(memory), int(threads)] = zd.Model(path, int(threads), memory=float(memory) * 1e6,
                                                                        flags=zd.DISK if float(memory) else 0)
    ids = np.random.default_rng(1).integers(0, 49152, max(PROMPTS)).tolist()
    for i in range(int(rounds)):
        for key in turns(list(models), i):
            measure(models[key], ids, lambda what, n, ms: runs.setdefault((key, what, n), []).append(ms))
    lines = [dict(first, rounds=int(rounds), ended=time.strftime('%H:%M'))]
    for ((model, memory, threads), what, n), ms in runs.items():
        lines.append(dict(model=model, limit_mb=memory, threads=threads, what=what, n=n, ms=middle(ms),
                          range=[round(min(ms), 3), round(max(ms), 3)]))
    append(out, lines)


if __name__ == '__main__':
    main(*sys.argv[1:])
