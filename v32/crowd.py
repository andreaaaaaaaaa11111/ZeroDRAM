"""crowd.py FOLDER: in a prompt, how many experts of a layer matter? Those with the smallest sum of shares are left out until
a part of all shares is gone."""
import sys, numpy as np
at, E, T = sys.argv[1], 256, 7
pick = [np.fromfile(f'{at}/{l}.pick', 'i4').reshape(-1, T)[:, :6] for l in range(43)]
share = [np.fromfile(f'{at}/{l}.share', 'f4').reshape(-1, T)[:, :6] for l in range(43)]
n = len(pick[0])
print('rows', n, 'sum of shares per row', float(share[10].sum(1).mean()))
for N in 16, 32, 64, 128, 256, 512:
    row = []
    for budget in 0, .02, .05, .1, .15, .2:
        need = []
        for l in range(3, 43):
            for a in range(0, n - N + 1, max(N, 128)):
                p, s = pick[l][a:a + N], share[l][a:a + N]; ok = p >= 0
                w = np.bincount(p[ok], s[ok], E); w = np.sort(w[w > 0])
                gone = np.searchsorted(np.cumsum(w), budget * w.sum())
                need.append(len(w) - gone)
        row.append(np.mean(need))
    print(f'{N:4d} rows: experts per layer', *(f'{x:6.1f}' for x in row), '  left', *(f'{x / row[0]:.2f}' for x in row))
