"""How much smaller would the error of the results be if the rounding errors kept away from the strongest directions of the inputs?"""
import numpy as np, sys, time
D = 2048
def load(folder, l):
    c = np.fromfile(f'{folder}/c{l}', 'u1').reshape(-1, D).astype('f4')
    s = np.fromfile(f'{folder}/s{l}', 'f4').reshape(-1, 2)
    u = np.fromfile(f'{folder}/u{l}', [('row', 'i4'), ('expert', 'i4'), ('share', 'f4')])
    return (c - s[:, 1:]) * s[:, :1], u
rng = np.random.default_rng(1)
def feed(V, lam, d, noise):
    """Errors with feedback in the order of the inputs: x = V z + e, var z = lam, var e = d."""
    n, k = V.shape
    P = np.diag(1 / lam) + (V / d[:, None]).T @ V
    e, acc = np.empty_like(noise), np.zeros((k, noise.shape[1]), 'f8')
    S = None
    for i in range(n):
        P -= np.outer(V[i], V[i]) / d[i]
        if i % 32 == 0: S = np.linalg.inv(P)
        else:  # downdate: P' = P - v v'/d
            w = S @ V[i]; S += np.outer(w, w) / (d[i] - V[i] @ w)
        g = S @ V[i]
        g /= d[i] + V[i] @ g
        e[i] = noise[i] - g @ acc
        acc += np.outer(V[i], e[i])
    return e
for l in (4, 14, 24, 34) if __name__ == "__main__" else ():
    X, u = load('cal', l); Y, v = load('tst', l)
    X, Y = X.astype('f8'), Y.astype('f8')
    # every use counts with its share squared
    wx = np.bincount(u['row'], weights=(u['share'] * (u['expert'] < 256))**2, minlength=len(X)); wy = np.bincount(v['row'], weights=(v['share'] * (v['expert'] < 256))**2, minlength=len(Y))
    X *= np.sqrt(wx / wx.mean())[:, None]; Y *= np.sqrt(wy / wy.mean())[:, None]
    H, Ht = X.T @ X / len(X), Y.T @ Y / len(Y)
    lam, Q = np.linalg.eigh(H); lam, Q = lam[::-1], Q[:, ::-1]
    noise = rng.standard_normal((D, 48))
    err = lambda e, h: float((e * (h @ e)).sum() / e.shape[1])
    base = err(noise, Ht); line = []
    for k in (8, 32, 64, 128, 256):
        V = Q[:, :k]; d = np.maximum(np.diag(H) - (V**2 * lam[:k]).sum(1), 1e-6 * np.diag(H).mean())
        e = feed(V, lam[:k], d, noise)
        line.append('%d: %.2f (top %.2f)' % (k, err(e, Ht) / base, lam[:k].sum() / lam.sum()))
    # all of it: Cholesky with damping
    for damp in (.03, .1):
        A = H + damp * np.diag(H).mean() * np.eye(D)
        L = np.linalg.cholesky(A[::-1, ::-1])[::-1, ::-1]  # A = U U' with U upper: later inputs first
        U = L / np.diag(L)[None]  # x_i = ...
        # e = inv(U') noise : unit lower triangular
        e = np.linalg.solve(U.T, noise)
        line.append('all(%.2f): %.2f' % (damp, err(e, Ht) / base))
    print('layer %d, trace of the test against calibration %.2f |' % (l, np.trace(Ht) / np.trace(H)), ', '.join(line), flush=True)
