"""Can the experts of later layers be foreseen from the ones that a token has taken so far (co-activation)? Trained on some texts, tested on others."""
import numpy as np, warnings; warnings.filterwarnings('ignore')
E = 256
train = 'it1 it2 en1 en2 en3 es fr de pt ru1 ja1 ko1 zh1 zh3 py1 py2 tr pl'.split(); test = 'it3 en4 py3 cpp ru2 zh2'.split()
D = {k: np.load('r.%s.npz' % k) for k in train + test}; lay = D['it1']['layers']; at = {int(l): i for i, l in enumerate(lay)}
def hot(k, l):
    p = D[k]['pick'][at[l]]; x = np.zeros((len(p), E), 'f4'); r, c = np.nonzero(p >= 0); x[r, p[r, c]] = 1; return x
def weigh(k, l):
    d = D[k]; p = d['pick'][at[l]]; x = np.zeros((len(p), E), 'f4'); r, c = np.nonzero(p >= 0); x[r, p[r, c]] = d['share'][at[l]][r, c]; return x
def recall(score, real):
    o = np.argpartition(-score, 8, 1)[:, :8]; r = np.take_along_axis(real, o, 1).sum(); return r / real.sum()
print('part of the right experts among the 8 foreseen ones, layers ahead:   1     2     3     5    10')
rows = {}
for l in (4, 10, 16, 22, 28):
    for h in (1, 2, 3, 5, 10):
        if l + h not in at: continue
        X = np.concatenate([np.concatenate([weigh(k, l - j) for j in range(4)] + [hot(k, l)], 1) for k in train]); Y = np.concatenate([hot(k, l + h) for k in train])
        mx, my = X.mean(0), Y.mean(0); A = (X - mx).T @ (X - mx); A[np.diag_indices(len(A))] += .003 * len(X); W = np.linalg.solve(A, (X - mx).T @ (Y - my))
        for name in ('choice so far', 'usual ones', 'same layer, last 8 tokens', 'both'):
            v = []
            for k in test:
                Xt = np.concatenate([weigh(k, l - j) for j in range(4)] + [hot(k, l)], 1); R = hot(k, l + h); s = (Xt - mx) @ W + my
                past = np.zeros_like(R); a = np.zeros(E, 'f4')
                for t in range(len(R)): past[t] = a; a = a * .917 + R[t]
                v.append(recall({'choice so far': s, 'usual ones': np.tile(my, (len(R), 1)), 'same layer, last 8 tokens': past, 'both': s + .06 * past}[name], R))
            rows.setdefault(name, {}).setdefault(h, []).append(np.mean(v))
for name, r in rows.items(): print('%-66s' % name + ' '.join('%.3f' % np.mean(r[h]) for h in (1, 2, 3, 5, 10)))
