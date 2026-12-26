"""The same for single experts: directions of the layer, of the expert's own inputs, or both."""
import numpy as np, warnings
warnings.filterwarnings('ignore')
from gain import load, feed, D
rng = np.random.default_rng(2)
noise = rng.standard_normal((D, 24))
for l in (4, 14, 24, 34):
    X, u = load('cal', l); Y, v = load('tst', l)
    X, Y = X.astype('f8'), Y.astype('f8')
    H = X.T @ X / len(X)
    cu, cv = np.bincount(u['expert'], minlength=257)[:256], np.bincount(v['expert'], minlength=257)[:256]
    ok = np.flatnonzero((cu >= 150) & (cv >= 60)); pick = rng.choice(ok, min(14, len(ok)), replace=False)
    out = []
    for e in pick:
        a, b = u[u['expert'] == e], v[v['expert'] == e]
        A, B = X[a['row']] * a['share'][:, None], Y[b['row']] * b['share'][:, None]
        He, Ht = A.T @ A / len(A), B.T @ B / len(B)
        err = lambda q: float(((B @ q)**2).sum() / len(B) / q.shape[1])
        base = err(noise); r = [len(A), len(B)]
        n = len(A)
        for way, k in ((0, 64), (1, 16), (1, 48), (.5, 64), (.8, 64)):
            G = way * He + (1 - way) * H * np.trace(He) / np.trace(H)
            lam, Q = np.linalg.eigh(G); lam, Q = lam[::-1][:k], Q[:, ::-1][:, :k]
            d = np.diag(G) - (Q**2 * lam).sum(1)
            d = np.maximum(d, .05 * np.diag(G) + 1e-3 * np.diag(G).mean())
            r.append(err(feed(Q, lam, d, noise)) / base)
        out.append(r)
    o = np.mean(out, 0)
    print('layer %d: %d experts, %.0f / %.0f tokens | layer 64: %.2f, own 16: %.2f, own 48: %.2f, half 64: %.2f, .8 64: %.2f' % (l, len(pick), *o), flush=True)
