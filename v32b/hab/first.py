"""first.py MODEL FLAGS MEMORY TEXT NAME PROMPT STEPS WAIT: the first prompt after opening, then single tokens."""
import sys, time, numpy as np, zerodram as zd
path, flags, memory, texts, name, n, steps, wait = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), float(sys.argv[8])
ids = [int(i) for i in np.load(texts)[name]]
with zd.Model(path, 8, flags, int(memory)) as m:
    time.sleep(wait)
    a = m.stats()
    with m.session(len(ids) + 8) as s:
        t0 = time.time(); s.append(ids[:n]); t1 = time.time(); b = m.stats()
        for i in ids[n:n + steps]: s.append([i])
        t2 = time.time(); c = m.stats()
    f = lambda x, y, k: y[k] - x[k]
    print('%-6s learn %d  prompt %4d: %6.0f ms %5d reads %5.0f MB | %3d single: %5.1f ms %5.1f reads %5.1f MB each' % (name, flags >> 5, n, (t1 - t0) * 1e3, f(a, b, 'experts_read'), f(a, b, 'moved') / 1e6,
          steps, (t2 - t1) / steps * 1e3, f(b, c, 'experts_read') / steps, f(b, c, 'moved') / steps / 1e6), flush=True)
