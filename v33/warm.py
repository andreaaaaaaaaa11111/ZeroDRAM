"""The time of a token without the disk: the same 24 tokens again and again, until all their experts are in memory or on
the GPU. warm.py MODEL MEMORY_MB:GPU_MB ...   milliseconds, reads and moves of a token in every round,
at the end a checksum of the states: every computer has to get the same."""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

import zerodram as zd

path, FIRST, COUNT = sys.argv[1], 4, 24
for way in sys.argv[2:]:
    memory, card = (float(x) for x in way.split(':'))
    with zd.Model(path, None, 0, int(memory * 1e6), **(dict(gpu=0, gpu_memory=int(card * 1e6)) if card else {})) as m:
        try:
            ids = m.encode(Path(zd.__file__).parents[2].joinpath('README.it.md').read_text())[:FIRST + COUNT]
        except zd.Error:  # a small file of the tests
            ids = [3 * i % 50 for i in range(FIRST + COUNT)]
        with m.session(64) as s:
            out = []
            for turn in range(14):
                s.rewind(0)
                s.append(ids[:FIRST])
                a, t = m.stats(), time.time()
                h = [np.ravel(s.append([i])).tobytes() for i in ids[FIRST:]]
                took, b = 1000 * (time.time() - t) / COUNT, m.stats()
                out.append('%.0f/%.1f/%.1f' % (took, (b['experts_read'] - a['experts_read']) / COUNT, (b['experts_copied'] - a['experts_copied']) / COUNT))
                print(way, out[-1], flush=True)
                if len(out) > 3 and out[-1].split('/')[1] == '0.0' == out[-3].split('/')[1]:
                    break
            print(way, hashlib.sha256(b''.join(h)).hexdigest()[:16], flush=True)
