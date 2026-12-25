"""ask2.py OUT MODEL MEMORY_MB PROMPT AFTER TEXT PREFER ...   The real engine: time and bytes of a prompt with an empty memory, and
how far the next AFTER tokens (with exact experts) are from those after an exact prompt. SKIP: tokens of the text before it."""
import json, os, sys, time
import numpy as np
import zerodram as zd
sys.path.insert(0, os.environ['S'] + '/big/hy/bench')
from common import forget
out, path, memory, prompt, after, text = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
real = path if os.path.exists(path) else path + '.part'
from zerodram import core
def whole(s, ids): # all states
    n = len(ids); lanes, x, before = (core.Lane * n)(), np.empty((n, s.model.dim), 'f'), np.arange(-1, n - 1, dtype='i4'); before[0] = -2
    for j, t in enumerate(ids): lanes[j] = core.Lane(s.h, int(t), x[j:].ctypes.data)
    core.check(core.library().zd_run_tree(lanes, before.ctypes.data, n)); return x
def logs(m, h):
    x = np.atleast_2d(m.scores(np.atleast_2d(h))).astype('d'); x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))
best, base = None, f'{out}.{os.path.basename(text)}.{prompt}.{after}.{os.environ.get("SKIP", 0)}.npy'
if os.path.exists(base): best = np.load(base).astype('d')
for p in ([0.] if best is None else []) + [float(x) for x in sys.argv[7:]]:
    forget(real)
    with zd.Model(path, 4, zd.LOCAL if real != path else 0, memory * 1e6) as m:
        if text.endswith('.json'): x = json.load(open(text)); prompt = x['first']; ids = np.array(x['ids'], 'i8')[:prompt + after]; after = len(ids) - prompt
        else: ids = m.encode(open(text).read())[int(os.environ.get('SKIP', 0)):][:prompt + after]
        with m.session(len(ids) + 8) as s:
            assert not m.dll.zd_prefer(m.h, p)
            a, t0 = m.stats(), time.perf_counter()
            h = s.append(ids[:prompt])
            took, b = time.perf_counter() - t0, m.stats()
            assert not m.dll.zd_prefer(m.h, 0)
            l = [logs(m, h)]
            for i in range(prompt, prompt + after, 64):
                l.append(logs(m, whole(s, ids[i:i + 64])))
            l = np.concatenate(l)
    if best is None: best = l; np.save(base, l.astype('f'))
    kl = (np.exp(best) * (best - l)).sum(1); at = np.arange(len(l) - 1)
    line = dict(text=os.path.basename(text), prompt=prompt, prefer=p, memory=memory, seconds=round(took, 2), reads=b['experts_read'] - a['experts_read'], gb=round((b['moved'] - a['moved']) / 1e9, 2),
                first=round(float(kl[0]), 5), kl=round(float(kl.mean()), 5), half=round(float(np.median(kl)), 5), same=round(float((l.argmax(1) == best.argmax(1)).mean()), 3), loss=round(float(-l[at, ids[prompt:]].mean()), 4) if after else 0, note=os.environ.get('NOTE', ''))
    print(line, flush=True); open(out, 'a').write(json.dumps(line) + '\n')
