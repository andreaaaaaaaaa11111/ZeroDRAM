"""Do the scales of the columns want a correction after the numbers have been rounded again? With real experts of V4."""
import ctypes as C, numpy as np, os, sys
from one import S, File, lib
from curves4 import arrived, numbers, P
lib.zd_lighten.restype = C.c_int64
f = File(S + '/t/four/m/deepseek-v4-flash.zdram.part')
ok = np.flatnonzero(arrived(f) & (np.arange(len(f.entry)) % f.E != f.E - 1))
rng = np.random.default_rng(1)
pick = np.sort(rng.choice(ok, 10, replace=False))
print('step part: error, with a scale per column, with one for all, mean of the scales, spread')
for step in (1.5, 1.75, 2., 2.5, 3., 4.):
    out = []
    for e in pick:
        b = f.expert(int(e)).copy()
        c = np.empty(len(b) + (1 << 20), 'u1')
        m = lib.zd_lighten(C.c_int64(f.D), C.c_int64(f.H), 1, C.c_float(step), C.c_float(.5), P(b), C.c_int64(len(b)), P(c), C.c_int64(len(c)))
        row = []
        for p in (0, 1):
            v, w = numbers(f, b, p), numbers(f, c[:m], p) * np.float32(step)
            vw, ww, vv = (v * w).sum(0), (w * w).sum(0), (v * v).sum(0)
            a = np.where(ww > 0, vw / np.maximum(ww, 1e-9), 1)
            e0, e1, e2 = (vv - 2 * vw + ww).sum(), (vv - vw * a).sum(), vv.sum() - vw.sum()**2 / ww.sum()
            row += [e0 / v.size, e1 / e0, e2 / e0, np.average(a, weights=ww + 1e-9), a.std()]
        out.append(row)
    o = np.mean(out, 0)
    print('%4.2f ' % step + ' | '.join('%.3f x%.3f x%.3f mean %.3f spread %.3f' % tuple(o[i:i + 5]) for i in (0, 5)))
