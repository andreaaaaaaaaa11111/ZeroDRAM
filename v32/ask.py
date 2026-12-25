"""ask.py OUT MODEL MEMORY_MB TOKENS TEXT PROMPT SETTING ...   A prompt of PROMPT tokens without the experts that count little.

SETTING: BUDGET[:ONE[:LAST]]. The divergence is that of the rows after the prompt, which have exact experts."""
import ctypes as C, json, os, sys, time
import numpy as np
import zerodram as zd
from zerodram import core
out, path, memory, count, text, prompt = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
dll = core.library()
dll.zd_shadow.argtypes = [C.c_void_p, C.c_char_p]
def logs(m, h):
    x = m.scores(h).astype('d'); x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))
def whole(s, ids):
    n = len(ids); lanes, x, before = (core.Lane * n)(), np.empty((n, s.model.dim), 'f'), np.arange(-1, n - 1, dtype='i4'); before[0] = -2
    for j, t in enumerate(ids): lanes[j] = core.Lane(s.h, int(t), x[j:].ctypes.data)
    core.check(dll.zd_run_tree(lanes, before.ctypes.data, n)); return x
with zd.Model(path, 4, zd.LOCAL, memory * 1e6) as m:
    ids = m.encode(open(text).read())[int(os.environ.get('SKIP', 0)):][:count]; n = len(ids); best = None
    for a in [''] + sys.argv[7:]:
        q = (a + ':1:0').split(':') if a else ['0', '1', '0']
        os.environ.update(ZD_PROMPT=str(prompt), ZD_BUDGET=q[0], ZD_ONE=q[1] or '1', ZD_LAST=q[2] if len(q) > 2 and q[2] else '0')
        v = np.zeros(5); dll.zd_shadow(v.ctypes.data, None); t0 = time.perf_counter()
        with m.session(n + 8) as s: l = logs(m, whole(s, ids)[prompt - 1:])
        dll.zd_shadow(v.ctypes.data, None)
        if best is None: best = l
        kl = (np.exp(best) * (best - l)).sum(1); at = np.arange(len(l) - 1)
        line = dict(text=os.path.basename(text), prompt=prompt, rule=a, kl=round(float(kl.mean()), 5), first=round(float(kl[0]), 5), first16=round(float(kl[:16].mean()), 5), half=round(float(np.median(kl)), 5),
                    same=round(float((l.argmax(1) == best.argmax(1)).mean()), 3), loss=round(float(-l[at, ids[prompt:]].mean()), 4), needed=round(v[0] / 40, 1), read=round(v[1] / 40, 1), s=round(time.perf_counter() - t0, 1))
        print(line, flush=True); open(out, 'a').write(json.dumps(line) + '\n')
