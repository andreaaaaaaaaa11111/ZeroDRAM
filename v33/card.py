"""How fast is DeepSeek V4 if a GPU has the experts that are used most? card.py MODEL OUT [MEMORY_MB:GPU_MB:PREFER ...]
Every line: the last 96 tokens of a text that come one by one, after the buffers are full. a, b: milliseconds of a token
without reads, and of a read, by the least squares."""
import json
import sys
import time
from pathlib import Path

import numpy as np

import zerodram as zd

path, out = sys.argv[1:3]
ways = [[float(x) for x in w.split(':')] for w in sys.argv[3:]] or [
    (24000, 12000, 0), (24000, 0, 0), (40000, 21000, 0), (24000, 12000, 1), (40000, 0, 0), (8000, 8000, 0), (8000, 0, 0)]
PROMPT, COUNT, LAST, WAIT = 64, 192, 96, 80
states = {}
with open(f'{out}/card.jsonl', 'a') as log:
    for memory, card, prefer in ways:
        t = time.time()
        with zd.Model(path, None, 0, int(memory * 1e6), **(dict(gpu=0, gpu_memory=int(card * 1e6)) if card else {}), prefer=prefer) as m:
            opened = time.time() - t
            ids = m.encode(Path('/content/z/README.it.md').read_text())[:PROMPT + COUNT]
            before = -1
            while (now := m.stats()['experts_read'] + m.stats()['experts_copied']) != before and time.time() - t < WAIT:
                before = now  # the buffers fill up
                time.sleep(3)
            filled, start = time.time() - t, m.stats()
            with m.session(PROMPT + COUNT) as s:
                t = time.time()
                h = [s.append(ids[:PROMPT])]
                first = time.time() - t
                rows = []
                for i in ids[PROMPT:]:
                    a, t = m.stats(), time.time()
                    h.append(s.append([i]))
                    b = m.stats()
                    rows.append((1000 * (time.time() - t), b['experts_read'] - a['experts_read'], b['experts_copied'] - a['experts_copied']))
            x = np.array(rows)[-LAST:]
            h = np.stack([np.ravel(v) for v in h])
            same = None if prefer else bool(np.array_equal(states.setdefault('exact', h), h))
            fit = np.polyfit(x[:, 1], x[:, 0], 1) if x[:, 1].std() else (0, x[:, 0].mean())
            line = dict(memory=memory, gpu_memory=card, prefer=prefer, ms=round(x[:, 0].mean(), 1), median=round(float(np.median(x[:, 0])), 1),
                        reads=round(x[:, 1].mean(), 1), moved=round(x[:, 2].mean(), 2), a=round(fit[1], 1), b=round(fit[0], 2),
                        prompt_s=round(first, 2), filled_s=round(filled), opened_s=round(opened, 1), same=same, tier=m.tier,
                        gpu=m.stats()['gpu'], resident=int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0]) * 1024)
            print(json.dumps(line), flush=True)
            log.write(json.dumps(line | dict(rows=[[round(float(v), 2) for v in r] for r in rows])) + '\n')
            log.flush()
