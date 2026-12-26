"""laps.py MODEL MEMORY TOKENS [TEXT]: single tokens of a text under a memory limit; a tree with timers prints its laps."""
import sys, time, numpy as np, zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
ids = [int(i) for i in np.load(S + '/t/dna/texts.npz')[sys.argv[4] if len(sys.argv) > 4 else 'it3']]
n = int(sys.argv[3])
with zd.Model(sys.argv[1], int(__import__("os").environ.get("T", 8)), 0, int(float(sys.argv[2]))) as m:
    time.sleep(float(__import__("os").environ.get("W", 3)))
    s = m.session(4096)
    s.append(ids[:300])
    before = m.stats()
    T, H = [], []
    for i in range(n):
        t = time.time()
        h = s.append(ids[300 + i:301 + i])
        u = time.time()
        m.select(h, 1)
        T.append(u - t)
        H.append(time.time() - u)
    after = m.stats()
    T, H = np.array(T[n // 4:]) * 1e3, np.array(H[n // 4:]) * 1e3
    reads = (after.experts_read - before.experts_read) / n if hasattr(after, 'experts_read') else (after['experts_read'] - before['experts_read']) / n
    print('pass: median %.2f mean %.2f ms; choice of the word: median %.2f ms; reads per token %.2f'
          % (np.median(T), T.mean(), np.median(H), reads), flush=True)
