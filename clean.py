"""Takes out the sample rows that share 24 tokens in a row with a test. python clean.py FILE.npz"""
import sys

import numpy as np

path, n = sys.argv[1], 24
d = dict(np.load(path))


def grams(x):
    h = np.zeros((len(x), x.shape[1] - n + 1), 'u8')
    for i in range(n):
        h = h * np.uint64(1099511628211) + x[:, i:x.shape[1] - n + 1 + i].astype('u8')
    return h


seen = np.unique(grams(d['test']))
hit = np.isin(grams(d['train']), seen).sum(1)
keep = np.flatnonzero(hit == 0)
print('rows with something in common', (hit > 0).sum(), 'of', len(hit))
d['train'] = d['train'][keep[:len(keep) // 16 * 16]]
np.savez(path, **d)
print('left', d['train'].shape)
