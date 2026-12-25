"""sim.py OUT MODEL MEMORY_MB TOKENS PASS TEXT ROOM SETTING ...   What a memory with ROOM experts per layer would do, in long passes.

SETTING: NAME=VALUE,...  of ZD_SKIP ZD_MARGIN ZD_NORM ZD_GHOST ZD_POWER ZD_FADE (without ZD_). The first run is exact."""
import ctypes as C, json, os, sys, time
import numpy as np
import zerodram as zd
from zerodram import core
out, path, memory, count, step, text, room = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7])
sets = [dict((k, v) for k, v in (x.split('=') for x in a.split(',') if x)) for a in sys.argv[8:]]
NAMES = 'SKIP MARGIN NORM GHOST POWER FADE SIM SUB WEIGH ALPHA TILT FROM TO SHAPE'.split()
LOCAL = int(os.environ.get('LOCAL', zd.LOCAL))
SKIPPED = 128  # tokens at the beginning that only fill the memory
os.environ['ZD_SIM'] = str(room)
def logs(m, h):
    x = m.scores(h).astype('d'); x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))
dll = core.library()
dll.zd_shadow.argtypes = [C.c_void_p, C.c_char_p]
def whole(s, ids): # all states of a long pass
    n = len(ids); lanes, x, before = (core.Lane * n)(), np.empty((n, s.model.dim), 'f'), np.arange(-1, n - 1, dtype='i4'); before[0] = -2
    for j, t in enumerate(ids): lanes[j] = core.Lane(s.h, int(t), x[j:].ctypes.data)
    core.check(dll.zd_run_tree(lanes, before.ctypes.data, n)); return x
def shadow(save=None):
    v = np.zeros(5); dll.zd_shadow(v.ctypes.data, save.encode() if save else None); return v
with zd.Model(path, 4, LOCAL, memory * 1e6) as m:
    ids = m.encode(open(text).read())[:count]
    def run(o):
        for n in NAMES: os.environ['ZD_' + n] = o.get(n, '.99' if n == 'FADE' else str(room) if n == 'SIM' else '1' if n == 'ALPHA' else '99' if n == 'TO' else '1/1/1/1' if n == 'SHAPE' else '0')
        shadow(); t0 = time.perf_counter(); h = []
        with m.session(len(ids) + step) as s:
            for i in range(0, len(ids), step):
                part = ids[i:i + step]
                h.append(whole(s, part))
        return np.concatenate(h), time.perf_counter() - t0, shadow(os.environ.get('SAVE') if not o else None)
    best = None
    for o in [{}] + sets:
        h, took, v = run(o)
        if best is None: best = h; continue_ = True
        kl = loss = same = n = 0
        for i in range(SKIPPED, len(ids) - 1, 16):
            e = min(i + 16, len(ids) - 1); a, b, at = logs(m, best[i:e]), logs(m, h[i:e]), np.arange(e - i)
            kl += (np.exp(a) * (a - b)).sum(); loss -= b[at, ids[i + 1:e + 1]].sum(); same += (a.argmax(1) == b.argmax(1)).sum(); n += e - i
        r = max(v[3], 1)
        f = lambda x, d: round(float(x), d)
        line = dict(text=os.path.basename(text), room=room, **o, tokens=n, kl=f(kl / n, 5), loss=f(loss / n, 4), same=f(same / n, 3),
                    hits=f(v[0] / r, 1), reads=f(v[1] / r, 1), left=f(v[2] / r, 1), swapped=f(v[4] / r, 1), s=f(took, 1))
        print(line, flush=True)
        with open(out, 'a') as f: f.write(json.dumps(line) + '\n')
