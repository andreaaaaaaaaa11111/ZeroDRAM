"""How size and harm of a step depend on the bits of an expert: 400 experts of Qwen4 and the one of V4."""
import ctypes as C, numpy as np, time, os
from concurrent.futures import ThreadPoolExecutor
from one import S, File, lib
from fast import run, numbers, f, P
STEPS = (1.25, 1.5, 1.75, 2., 2.5, 3., 4., 6., 8.)
rng = np.random.default_rng(5)
size = f.entry['bytes'].astype(float)
bits = size * 8 / (3 * f.D * f.H)
pick = np.sort(rng.choice([i for i in range(len(size)) if i % f.E != f.E - 1], 400, replace=False))
print('bits of the experts of Qwen4: %s' % np.quantile(bits, [0, .05, .25, .5, .75, .95, 1]).round(2))
t = time.time()


def job(e):
    b = f.expert(int(e))
    old = [numbers(b, p) for p in (0, 1)]
    out = []
    for step in STEPS:
        c, _ = run(lib.zd_lighten, b, step)
        h = [((v - numbers(c, p) * step)**2).mean() for p, v in enumerate(old)]
        out.append((len(c) / len(b), (2 * h[0] + h[1]) / 3))
    return out


with ThreadPoolExecutor(3) as pool:
    r = np.array(list(pool.map(job, pick)))  # [experts][steps][size, harm]
np.savez('curves.npz', bits=bits[pick], r=r, steps=STEPS)
b = bits[pick]
print('%.0f s' % (time.time() - t))
print('bits    n ' + ' '.join('%12g' % s for s in STEPS))
for lo, hi in zip([0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6], [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 9]):
    m = (b >= lo) & (b < hi)
    if m.sum():
        print('%.2f %4d ' % (b[m].mean(), m.sum()) + ' '.join('%5.3f/%6.3f' % tuple(x) for x in r[m].mean(0)))
