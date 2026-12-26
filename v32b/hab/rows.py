"""rows.py MODEL MEMORY: the time of a pass with 1, 2, 3, .. new tokens of one text."""
import sys, time, numpy as np, zerodram as zd
ids = [int(i) for i in np.load('/private/tmp/claude-501/s/054643510231/scratchpad/t/dna/texts.npz')['it3']]
with zd.Model(sys.argv[1], 8, 0, int(float(sys.argv[2]))) as m:
    time.sleep(3)
    s = m.session(4096); s.append(ids[:300]); at = 300
    T = {r: [] for r in (1, 2, 3, 4, 6, 8)}
    for i in range(int(sys.argv[3])):
        for r in T:
            t = time.time(); h = s.append(ids[at:at + r]); T[r].append(time.time() - t); at += r
            if at > len(ids) - 10: at = 300; s.rewind(300) if hasattr(s, 'rewind') else None
    t = time.time(); [m.scores(h) for _ in range(10)]; head = (time.time() - t) / 10
    b = np.median(T[1])
    print('memory', sys.argv[2], ' head alone %.1f ms' % (head * 1e3)); print(' '.join('%d: %.1f ms (%.2f)' % (r, np.median(v) * 1e3, np.median(v) / b) for r, v in T.items()), flush=True)
