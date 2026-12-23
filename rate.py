"""How good is the format at low rates? Squared error over the variance for normal and Laplace numbers whose blocks have
different sizes, against entropy-coded scalars and the limit of Shannon. rate.py"""
import numpy as np

rng = np.random.default_rng(1)
C = 32
ORDER = [4 * (o & 7) + (o >> 3) for o in range(C)]
label = lambda s, q: 2 * ((s >> 3 ^ s ^ q) & 1) + (s >> 2 & 1)


def trellis(w, b, sub=1):
    """w [N, 32] in steps. Squared errors [N] of the best path with b bits."""
    lo, hi = -(1 << b - 1), (1 << b - 1) - 1
    u = w[:, ORDER] - .5
    cost = np.empty((len(w), C, 4))
    for l in range(4):
        v = 4 * np.rint((u - l) / 4) + l
        v = np.clip(v, lo + ((l - lo) & 3), hi - ((hi - l) & 3))
        cost[:, :, l] = (u - v)**2
    best = np.full(len(w), 1e9)
    for start in range(16):
        t = np.full((len(w), 16), 1e9)
        t[:, start] = 0
        for o in range(C):
            new = np.empty_like(t)
            for s in range(16):
                pa, pb = s >> 1, s >> 1 | 8
                new[:, s] = np.minimum(t[:, pa] + cost[:, o, label(pa, s & 1)], t[:, pb] + cost[:, o, label(pb, s & 1)])
            t = new
        best = np.minimum(best, t[:, start])
    return best


def curve(x):
    """Rates and errors per number of the best mixture for several prices. x [blocks, 4, 32]."""
    N = len(x)
    out = []
    kinds = [(0, 1.)] + [(b, s) for b in range(2, 8) for s in (1., 1.5)]
    for step in np.geomspace(.25, 6, 14):
        w = x.reshape(-1, C) / step
        d, r = [], []
        for b, s in kinds:
            e = (w**2).sum(1) if not b else trellis(w / s, b) * s * s
            d.append(e.reshape(N, 4).sum(1))
            r.append(np.full(N, 128. * (b - 1) + 8 if b else 4.))
        d, r = np.array(d), np.array(r)
        k = (d + .5 * r).argmin(0)
        i = np.arange(N)
        out.append((r[k, i].sum() / x.size, d[k, i].sum() * step**2 / (x**2).sum()))
    return np.array(out)


def limit(var, rates):
    """Reverse water filling for normal numbers with these variances."""
    res = []
    for r in rates:
        a, b = 1e-9, var.max()
        for _ in range(60):
            t = (a + b) / 2
            got = (.5 * np.log2(np.maximum(var / t, 1))).mean()
            a, b = (t, b) if got > r else (a, t)
        res.append(np.minimum(var, t).sum() / var.sum())
    return np.array(res)


for spread in (0, .5, 1.):
    var = np.exp(rng.normal(0, 1, 400) * spread * 2)
    x = rng.normal(0, 1, (400, 4, C)) * np.sqrt(var)[:, None, None]
    c = curve(x)
    l = limit(var, c[:, 0])
    print(f'normal, blocks differ by e^{spread}: ' + '  '.join(f'{r:.2f} bits {d:.3f} (limit {t:.3f})' for (r, d), t in zip(c, l)))
