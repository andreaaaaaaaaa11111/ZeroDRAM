"""personal.py OUT TARGET [PROFILE [sized]]: a copy of Qwen4 in which the experts that a profile hardly uses are lighter."""
import ctypes as C, numpy as np, sys, time
import direct
from one import S, File
from alloc import alloc, blend, STEPS
from concurrent.futures import ThreadPoolExecutor
out, target = sys.argv[1], float(sys.argv[2])
f = File(S + '/t/hab/plain.zdram')
u = np.load(S + '/t/light/uses.npz')
names, uses, length, usual, size = list(u['names']), u['uses'], u['length'], u['often'], u['size']
P = {'it+en+code': 'it1 it2 en1 en2 en3 py1 py2'.split(), 'it': ['it1', 'it2'], 'usual': []}
i = [names.index(k) for k in P[sys.argv[3] if len(sys.argv) > 3 else 'it+en+code']]
share = blend(uses[i].sum(0), length[i].sum(), usual) if i else usual
k, s, h = alloc(share, usual, size, 3 * f.D * f.H, target * size.sum(), len(sys.argv) < 5)
step = STEPS[k]
print('steps', ' '.join('%g:%.2f' % (a, b) for a, b in zip(STEPS, np.bincount(k.ravel(), weights=size.ravel(), minlength=len(STEPS)) / size.sum()) if b > .004), flush=True)
which, plain, own = {}, direct.lighten, File.expert


def expert(self, i):
    b = own(self, i)
    which[b.ctypes.data] = i
    return b


def lighten(f, b, s, lam=.5):
    e = which[b.ctypes.data]
    s = float(step[e // f.E, e % f.E])
    return b if s == 1 else plain(f, b, s, lam)


File.expert, direct.lighten, direct.tight = expert, lighten, lambda f, b: 1
direct.build(S + '/t/hab/plain.zdram', out, 1., .5, 3)
