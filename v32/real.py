"""rough.py OUT MODEL MEMORY_MB TOKENS TEXT PREFER:INSTEAD[:ROUGH] ...: divergence from the exact answers, and what is read"""
import json, os, sys, time
import numpy as np
import zerodram as zd
out, path, memory, count, text = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sets = [tuple(float(x) for x in (a + ':0').split(':')[:3]) for a in sys.argv[6:]]
BEFORE, WARM = 48, 24
LOCAL = int(os.environ.get('LOCAL', zd.LOCAL))
def logs(m, h):
    x = m.scores(h).astype('d'); x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))
def run(prefer, instead, rough):
    t0 = time.perf_counter()
    with zd.Model(path, 4, LOCAL, memory * 1e6, prefer=prefer, instead=instead, rough=rough) as m:
        ids = m.encode(open(text).read())[:BEFORE + WARM + count]
        t1 = time.perf_counter()
        with m.session(len(ids)) as s:
            s.append(ids[:BEFORE])
            for t in ids[BEFORE:BEFORE + WARM]: s.append([t])
            a, start = m.stats(), time.perf_counter()
            h = np.stack([s.append([t]) for t in ids[BEFORE + WARM:]])
            took, b = time.perf_counter() - start, m.stats()
        l = np.concatenate([logs(m, h[i:i + 16]) for i in range(0, len(h), 16)])
    n = len(h)
    return ids, l, dict(ms=round(1000 * took / n, 1), reads=round((b['experts_read'] - a['experts_read']) / n, 1),
                        mb=round((b['moved'] - a['moved']) / n / 1e6, 1), uses=round((b['experts'] - a['experts']) / n, 1),
                        held=round(b['weights_held'] / 1e9, 2), open_s=round(t1 - t0, 1))
best, kept = None, f'{os.path.dirname(os.path.abspath(out))}/exact.{os.path.basename(text)}.{count}.npy' # does not depend on the memory
if os.path.exists(kept): best = np.load(kept).astype('d')
for p, r, k in ([(0, 0, 0)] if best is None else []) + sets:
    ids, l, x = run(p, r, k)
    if best is None: best = l; np.save(kept, l.astype('f'))
    at = np.arange(len(l) - 1)
    line = dict(text=os.path.basename(text), prefer=p, instead=r, rough=k, tokens=len(l), kl=round(float((np.exp(best) * (best - l)).sum(1).mean()), 5),
                loss=round(float(-l[at, ids[BEFORE + WARM + 1:]].mean()), 4), same=round(float((l.argmax(1) == best.argmax(1)).mean()), 3), **x, memory=memory, note=os.environ.get('NOTE', ''))
    print(line, flush=True)
    with open(out, 'a') as f: f.write(json.dumps(line) + '\n')
