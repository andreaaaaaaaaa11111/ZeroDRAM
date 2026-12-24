"""How far apart are the numbers that a file keeps in half precision? ranges.py PARTS [layers]"""
import pickle
import sys

import numpy as np

parts, layers = sys.argv[1], [int(x) for x in sys.argv[2:]] or range(0, 36, 5)
worst = {}


def look(name, x, unit):
    x = np.asarray(x, 'd').ravel()
    y = x / unit
    h = y.astype('<f2').astype('d')
    e = np.abs(h - y) / np.maximum(np.abs(y), 1e-300) * (x != 0)
    a = np.abs(y[y != 0])
    worst.setdefault(name, []).append((a.max(), np.median(a), a.min(), (a < 2.**-14).mean(), e.max(), np.sqrt((e**2).mean())))


for i in layers:
    l = pickle.load(open(f'{parts}/{i}.pickle', 'rb'))
    for n, m in zip('AOMD', l['m']):
        look(n + 's', m[2], np.abs(m[2]).max())
        look(n + 'b', m[3], np.abs(m[3]).max())
    for n in ('n1', 'z1', 'ao', 'zo', 'nq', 'nk', 'n2', 'z2', 'zd'):
        look(n, l[n], 1.)
print('      largest    median  smallest  subnormal  worst error  rms error (of a layer: the worst one)')
for n, v in worst.items():
    v = np.array(v)
    print(f'{n:3s} {v[:, 0].max():9.3g} {v[:, 1].min():9.3g} {v[:, 2].min():9.3g} {v[:, 3].max():9.3f} {v[:, 4].max():11.3g} {v[:, 5].max():11.3g}')
