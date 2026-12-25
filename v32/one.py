import os, sys, time
import numpy as np
import zerodram as zd
path, memory, count, text = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
with zd.Model(path, 4, int(os.environ.get('LOCAL', zd.LOCAL)), memory * 1e6, prefer=float(os.environ.get('PREFER', 0))) as m:
    ids = m.encode(open(text).read())[:72 + count]
    with m.session(len(ids)) as s:
        s.append(ids[:48])
        for t in ids[48:72]: s.append([t])
        a, start = m.stats(), time.perf_counter()
        h = np.stack([s.append([t]) for t in ids[72:]])
        took, b = time.perf_counter() - start, m.stats()
    n = len(h)
    print('%.0f ms per token, %.1f reads, %.0f MB, sum %.6f' % (1000 * took / n, (b['experts_read'] - a['experts_read']) / n, (b['moved'] - a['moved']) / n / 1e6, float(np.abs(h).sum())))
