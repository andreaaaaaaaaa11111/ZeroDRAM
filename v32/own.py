"""own.py MODEL MEMORY TOKENS OUT QUESTION: an answer of the model itself, always the best token, with exact experts"""
import json, sys, time
import numpy as np, zerodram as zd
path, memory, count, out, ask = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
with zd.Model(path, 4, zd.LOCAL, memory * 1e6) as m:
    ids = list(m.chat([{'role': 'user', 'content': ask}])) if hasattr(m, 'chat') else list(m.encode(ask))
    first, t0 = len(ids), time.time()
    with m.session(first + count + 8) as s:
        h = s.append(ids)
        for i in range(count):
            t = int(m.select(h, 1)[0].reshape(-1)[0])
            ids.append(t); h = s.append([t])
            if i % 25 == 0: json.dump(dict(first=first, ids=[int(x) for x in ids]), open(out, 'w')); print(i, round(time.time() - t0), flush=True)
    json.dump(dict(first=first, ids=[int(x) for x in ids]), open(out, 'w'))
    print(m.decode(ids[first:]))
