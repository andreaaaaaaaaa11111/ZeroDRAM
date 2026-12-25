"""prune.py FILE.f32 ...: how much of an expert's result do its most important hidden units give, in a fixed order?"""
import os, sys
import numpy as np
D, M = 4096, 2048
for f in sys.argv[1:]:
    a = np.fromfile(f, 'f').reshape(-1, 2 * D + M)
    n = len(a); k = n * 4 // 5
    u, y = a[:, D:D + M].astype('d'), a[:, D + M:].astype('d')
    if n < 2600: print(os.path.basename(f), n, 'too few'); continue
    W, *_ = np.linalg.lstsq(np.concatenate([u, np.ones((n, 1))], 1), y, rcond=None)
    fit = ((y - u @ W[:-1] - W[-1]) ** 2).sum() / (y ** 2).sum()
    W = W[:-1]; m = u[:k].mean(0)
    size = ((u[:k] - m) ** 2).mean(0) * (W ** 2).sum(1); order = np.argsort(-size)
    line = '%s n=%d fit %.1e' % (os.path.basename(f)[:-4], n, fit); t = u[k:] - m; power = (y[k:] ** 2).sum()
    for q in (0, 32, 64, 128, 256, 512, 1024, 1536):
        rest = order[q:]; line += ' %d:%.3f' % (q, ((t[:, rest] @ W[rest]) ** 2).sum() / power)
    print(line, flush=True)
