"""How broad must the texts of a profile be? Estimated harm for texts that were not counted, with the steps of several profiles."""
import numpy as np, struct
from alloc import alloc, blend, HARM, BITS, at, STEPS, S
u = np.load('uses.npz')
names, uses, length, usual, size = list(u['names']), u['uses'].astype('f8'), u['length'], u['often'].astype('f8'), u['size'].astype('f8')
L, E = usual.shape
gen = {}
for k in 'it en eu ru zh ar code math'.split():
    b = open(f'{S}/t/kinds/q/{k}.zdram.uses', 'rb').read()
    magic, _, n, tokens = struct.unpack_from('<8s2qd', b)
    x = np.frombuffer(b, '<f4', n, 32).reshape(L, -1)[:, :E]
    gen[k] = x.astype('f8'), tokens
W = 3 * 2048 * 512
def profile(nat, g):
    c, n = np.zeros((L, E)), 0
    for k in nat: c, n = c + uses[names.index(k)], n + length[names.index(k)]
    for k in g: c, n = c + gen[k][0], n + gen[k][1]
    return c, n
h = at(HARM, size * 8 / W, 0.)
def harm(steps, c):
    r = c / np.maximum(usual, 1e-6)
    return (r * np.take_along_axis(h, steps[..., None], -1)[..., 0]).sum() / (.28 * r.sum())
allnat = [k for k in names]
sets = {
  'A natural it en py': (['it1', 'it2', 'en1', 'en2', 'en3', 'py1', 'py2'], []),
  'B written it en code math': ([], ['it', 'en', 'code', 'math']),
  'C both': (['it1', 'it2', 'en1', 'en2', 'en3', 'py1', 'py2'], ['it', 'en', 'code', 'math']),
  'D C + other languages': (['it1', 'it2', 'en1', 'en2', 'en3', 'py1', 'py2', 'es', 'fr', 'de', 'pt', 'nl'], ['it', 'en', 'code', 'math', 'eu']),
  'E everything counted': ([k for k in names if k not in ('it3', 'en4', 'py3', 'cpp', 'ru2', 'zh2')], list(gen)),
  'F as the file says': ([], [])}
tests = 'it3 en4 py3 cpp ru2 zh2'.split()
print('names', names)
print('%-28s %5s ' % ('profile', 'size') + ' '.join('%6s' % t for t in tests))
for target in (.8, .65, .5):
    for name, (a, b) in sets.items():
        c, n = profile(a, b)
        for rest in ((.03,) if not n else (.03, .1, .2)):
            share = blend(c, n, usual, .3, rest) if n else usual
            k, _, _ = alloc(share, usual, size, W, target * size.sum())
            print('%-28s %5.2f ' % (name + ' %.2f' % rest, target) + ' '.join('%6.2f' % harm(k, uses[names.index(t)]) for t in tests))
