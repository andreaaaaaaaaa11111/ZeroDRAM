"""two.py OUT MODEL MEMORY_MB TOKENS TEXT ROOM SETTING ...   Fast where the model is sure, precise where it is not.

SETTING: X            one threshold for all tokens
         X:Y:P        X first; where the best next token has a probability below P, once more with Y
The first run is exact. One pass for the whole text, with an imagined memory of ROOM experts per layer."""
import ctypes as C, json, os, sys, time
import numpy as np
import zerodram as zd
from zerodram import core
out, path, memory, count, text, room = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
LOCAL = int(os.environ.get('LOCAL', zd.LOCAL))
SKIPPED = 128
os.environ['ZD_SIM'] = str(room)
dll = core.library()
dll.zd_shadow.argtypes = [C.c_void_p, C.c_char_p]
dll.zd_shadow_rows.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64]
def logs(m, h):
    x = m.scores(h).astype('d'); x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))
def whole(s, ids):
    n = len(ids); lanes, x, before = (core.Lane * n)(), np.empty((n, s.model.dim), 'f'), np.arange(-1, n - 1, dtype='i4'); before[0] = -2
    for j, t in enumerate(ids): lanes[j] = core.Lane(s.h, int(t), x[j:].ctypes.data)
    core.check(dll.zd_run_tree(lanes, before.ctypes.data, n)); return x
kept = {}
with zd.Model(path, 4, LOCAL, memory * 1e6) as m:
    if text.endswith('.json'): # an answer of the model: only its own tokens count
        x = json.load(open(text)); ids = np.array(x['ids'], 'i8'); SKIPPED = x['first'] - 1
    else: ids = m.encode(open(text).read())[:count]
    n = len(ids)
    def run(subs): # subs: thresholds of the positions
        subs = np.asarray(subs, 'f'); v = np.zeros(5); dll.zd_shadow(v.ctypes.data, None)
        dll.zd_shadow_rows(subs.ctypes.data, None, None, n); t0 = time.perf_counter()
        with m.session(n + 8) as s: h = whole(s, ids)
        per, lost = np.empty(n, 'f'), np.empty(n, 'f'); dll.zd_shadow_rows(None, per.ctypes.data, lost.ctypes.data, n)
        kl, p1, same, loss = (np.zeros(n) for _ in range(4))
        for i in range(0, n, 16):
            b = logs(m, h[i:i + 16]); k = len(b); at = np.arange(k)
            a = b if best is None else logs(m, best[i:i + 16])
            kl[i:i + k] = (np.exp(a) * (a - b)).sum(1); p1[i:i + k] = np.exp(b.max(1)); same[i:i + k] = a.argmax(1) == b.argmax(1)
            for j in range(k): loss[i + j] = -b[j, ids[i + j + 1]] if i + j + 1 < n else 0
        return h, dict(kl=kl, p1=p1, same=same, loss=loss, reads=per, lost=lost, s=time.perf_counter() - t0)
    best = None
    best, zero = run(np.zeros(n))
    def tell(name, x, redo=None):
        c = slice(SKIPPED, n - 1); f = lambda v, d: round(float(np.mean(v[c])), d)
        line = dict(text=os.path.basename(text), room=room, rule=name, tokens=n - 1 - SKIPPED, kl=f(x['kl'], 5), loss=f(x['loss'], 4), same=f(x['same'], 3), reads=f(x['reads'], 1), lost=f(x['lost'], 2),
                    sure=f(x['p1'] >= .9, 3), kl_sure=round(float(x['kl'][c][x['p1'][c] >= .9].mean()), 5), again=0 if redo is None else f(redo, 3), s=round(x['s'], 1))
        print(line, flush=True); open(out, 'a').write(json.dumps(line) + '\n')
        kept[name] = x
        if os.environ.get('SAVE'): np.savez(os.environ['SAVE'], **{a + '|' + b: v for a, q in kept.items() for b, v in q.items()})
    tell('exact', zero); loose = {}
    for a in sys.argv[7:]:
        q = [float(x) for x in a.split(':')]
        if q[0] not in loose:
            loose[q[0]] = run(np.full(n, q[0]))[1]
            tell(str(q[0]), loose[q[0]])
        if len(q) == 3:
            redo = loose[q[0]]['p1'] < q[2]
            tell(a, run(np.where(redo, q[1], q[0]))[1], redo)
