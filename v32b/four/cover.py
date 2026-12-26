"""How many of the uses of a kind the best experts for a mix of kinds cover, on rows that were not counted for the choice."""
import sys
import numpy as np
sys.argv = ['x']
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path[:0] = [S + '/t/sv4', S + '/t/four']
import os
os.environ.setdefault('ZERODRAM_LIBRARY', S + '/big/lightbuild3/libzerodram.dylib')
import pt, alloc4 as A, shares4 as H
K = pt.load(S + '/t/sv4/sv4.pt')
R = np.stack([np.asarray(K['routes', l]) for l in range(43)]).reshape(43, 64, 1024, 6)
E, own = 257, A.own
def share(rows): return np.stack([np.bincount(R[l, rows].ravel(), minlength=E) for l in range(43)]).ravel() / (len(rows) * 1024)
rng = np.random.default_rng(0)
sizes = (40, 50, 60, 70, 80, 90)
print('GB of experts:', *['%7d' % s for s in sizes])
for name, kinds in (('en,code,math', ('en', 'code', 'math')), ('en', ('en',)), ('math', ('math',)), ('code', ('code',))):
    got = {k: [] for k in kinds}
    for t in range(6):
        fit, test = {}, {}
        for k in kinds:
            r = rng.permutation(H.KIND[k]); n = len(r) * 3 // 4
            fit[k], test[k] = share(r[:n]), share(r[n:])
        s = sum(fit.values()) / len(kinds) + 1e-5 * A.usual
        o = np.argsort(-np.where(own, np.inf, s / A.size)); b = np.cumsum(A.size[o]) / 1e9
        for k in kinds:
            c = np.cumsum(np.where(own, 0, test[k])[o]); c /= c[-1]
            got[k].append([c[np.searchsorted(b, g) - 1] for g in sizes])
    for k in kinds: print('%-13s %-5s' % (name, k), *['%7.3f' % x for x in np.mean(got[k], 0)])
o = np.argsort(-np.where(own, np.inf, A.usual / A.size)); b = np.cumsum(A.size[o]) / 1e9
for k in ('en', 'code', 'math'):
    c = np.cumsum(np.where(own, 0, share(H.KIND[k]))[o]); c /= c[-1]
    print('%-13s %-5s' % ('usual', k), *['%7.3f' % c[np.searchsorted(b, g) - 1] for g in sizes])
