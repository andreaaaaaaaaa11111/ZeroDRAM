"""thumb.py DIR ...: how much of the results of an expert do its mean and small linear maps explain? Tested on the last fifth"""
import glob, os, sys
import numpy as np
D, M = 4096, 2048
for f in sorted(glob.glob(sys.argv[1] + '/*.f32')):
    a = np.fromfile(f, 'f').reshape(-1, 2 * D + M)
    n = len(a); k = n * 4 // 5
    if n < 100: print(os.path.basename(f), n, 'too few'); continue
    x, u, y = a[:, :D].astype('d'), a[:, D:D + M], a[:, D + M:].astype('d')
    x, y, tx, ty = x[:k], y[:k], x[k:], y[k:]
    power = (ty ** 2).sum()
    m, mx = y.mean(0), x.mean(0)
    line = '%s n=%d mean %.3f' % (os.path.basename(f)[:-4], n, ((ty - m) ** 2).sum() / power)
    X, Y, TX, TY = x - mx, y - m, tx - mx, ty - m
    G = X @ X.T; w, V = np.linalg.eigh(G)
    C = TX @ X.T @ V; B = V.T @ Y
    best = None
    for lam in [.003, .01, .03, .1, .3, 1, 3]:
        l = lam * np.trace(G) / k * 1.
        P = C @ (B / (w + l)[:, None])
        e = ((TY - P) ** 2).sum() / power
        if best is None or e < best[0]: best = (e, lam, l)
    line += ' | linear %.3f (%.3g)' % best[:2]
    fit = V @ (B * (w / (w + best[2]))[:, None])          # what it says on the training inputs
    U, s, Vt = np.linalg.svd(fit, full_matrices=False)
    P = C @ (B / (w + best[2])[:, None])
    for r in (2, 4, 8, 16, 32, 64):
        Q = P @ Vt[:r].T @ Vt[:r]
        line += ' r%d %.3f' % (r, ((TY - Q) ** 2).sum() / power)
    # Share of hidden units: how much of their power do the largest ones hold on average?
    p = np.sort(u[k:] ** 2, 1)[:, ::-1]; p = (p / p.sum(1, keepdims=True)).mean(0).cumsum()
    line += ' | units: 64 %.2f 128 %.2f 256 %.2f 512 %.2f' % tuple(p[[63, 127, 255, 511]])
    print(line, flush=True)
