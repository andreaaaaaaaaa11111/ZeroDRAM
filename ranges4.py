"""Numbers of DeepSeek V4 that the file keeps in half precision without a common factor: ranges4.py PARTS"""
import os
import pickle
import sys

import numpy as np

parts, worst = sys.argv[1], {}


def look(name, x, i):
    x = np.asarray(x, 'd').ravel()
    h = x.astype('<f2').astype('d')
    e = np.abs(h - x) / np.maximum(np.abs(x), 1e-300) * (x != 0)
    a = np.abs(x[x != 0])
    if len(a):
        worst.setdefault(name, []).append((a.max(), np.median(a), a.min(), (a < 2.**-14).mean(), e.max(), np.sqrt((e**2).mean()),
                                           np.sqrt(((h - x)**2).sum() / (x**2).sum()), i))


w = pickle.load(open(f'{parts}/whole.pickle', 'rb'))
look('mix', w['mix'], -1)
n = len([x for x in os.listdir(parts) if x.endswith('.npy')])
for i in range(n):
    l = pickle.load(open(f'{parts}/{i}.pickle', 'rb'))
    look('ha', l['ha'][0], i), look('hf', l['hf'][0], i)
    for k in ('n1', 'z1', 'n2', 'z2', 'qn', 'zb', 'ao', 'zo', 'kn', 'cn', 'place', 'icn', 'iplace'):
        if k in l:
            look(k, l[k], i)
print(n, 'layers. Of a layer the worst one, relative errors')
print('         largest    median  smallest  subnormal  worst error  rms error  error of all  layer')
for k, v in worst.items():
    v = np.array(v)
    print(f'{k:6s} {v[:, 0].max():9.3g} {v[:, 1].min():9.3g} {v[:, 2].min():9.3g} {v[:, 3].max():9.3f} {v[:, 4].max():11.3g} '
          f'{v[:, 5].max():11.3g} {v[:, 6].max():11.3g} {int(v[v[:, 5].argmax(), 7]):6d}')
