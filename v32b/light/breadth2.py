"""Like breadth.py, but tested on the answers that were set aside (chat), by kind."""
import numpy as np, struct
from alloc import alloc, blend, HARM, BITS, at, STEPS, S
u = np.load('uses.npz')
names, uses, length, usual, size = list(u['names']), u['uses'].astype('f8'), u['length'], u['often'].astype('f8'), u['size'].astype('f8')
L, E = usual.shape
KIND = 'it en eu ru zh ar code math'.split()
def load(folder):
    g = {}
    for k in KIND:
        b = open(f'{S}/t/kinds/{folder}/{k}.zdram.uses', 'rb').read()
        magic, _, n, tokens = struct.unpack_from('<8s2qd', b)
        g[k] = np.frombuffer(b, '<f4', n, 32).reshape(L, -1)[:, :E].astype('f8'), tokens
    return g
gen, test = load('q'), load('qt')
W = 3 * 2048 * 512
h = at(HARM, size * 8 / W, 0.)
def harm(steps, c):
    r = c / np.maximum(usual, 1e-6)
    return (r * np.take_along_axis(h, steps[..., None], -1)[..., 0]).sum() / (.28 * r.sum())
def mix(ks, nat=(), eq=True):
    c, n = np.zeros((L, E)), 0
    for k in ks: c, n = c + gen[k][0], n + gen[k][1]
    for k in nat: c, n = c + uses[names.index(k)], n + length[names.index(k)]
    return c, n
sets = {'file': ((), ()), 'it': (('it',), ()), 'it en code math': (('it', 'en', 'code', 'math'), ()), 'all 8': (KIND, ()),
        'it en code math + natural it en py': (('it', 'en', 'code', 'math'), ('it1', 'it2', 'en1', 'en2', 'en3', 'py1', 'py2')),
        'all 8 + all natural': (KIND, [k for k in names if k not in ('it3', 'en4', 'py3', 'cpp', 'ru2', 'zh2')])}
nat = 'it3 en4 py3 cpp ru2 zh2'.split()
print('%-46s' % 'chat answers (tests), then natural texts' + ' '.join('%5s' % k for k in KIND) + ' | ' + ' '.join('%5s' % k for k in nat))
for target in (.8, .65, .5):
    for name, (a, b) in sets.items():
        c, n = mix(a, b)
        for rest in ((.03,) if not n else (.03, .1, .25, .5)):
            share = blend(c, n, usual, .3, rest) if n else usual
            k, _, _ = alloc(share, usual, size, W, target * size.sum())
            print('%-46s' % ('%.2f %s, rest %.2f' % (target, name, rest)) + ' '.join('%5.2f' % harm(k, test[t][0]) for t in KIND) + ' | ' + ' '.join('%5.2f' % harm(k, uses[names.index(t)]) for t in nat))
