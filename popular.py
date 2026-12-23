"""Are the largest experts the most used ones? popular.py PARTS STATISTICS: share of the uses that fall on a part of the
experts, chosen by their uses in the samples or by their size in the file."""
import sys

import numpy as np
import torch

parts, S = sys.argv[1], torch.load(sys.argv[2], mmap=True)
sizes = np.stack([np.load(f'{parts}/{i}.npy') for i in range(48)]).astype(float)
uses = np.stack([S['uses', i].numpy() for i in range(48)]).astype(float)
uses /= uses.sum(1, keepdims=True)
print('correlation of the ranks', np.mean([np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1] for a, b in zip(sizes, uses)]))
for part in (1 / 16, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 7 / 8):
    row = []
    for score in (uses, uses / sizes, sizes):
        order = np.argsort(-score, axis=None)  # over all layers
        fit = np.cumsum(sizes.ravel()[order]) <= part * sizes.sum()
        row.append(uses.ravel()[order[fit]].sum() / 48)
    print('%.3f of the bytes: by uses %.3f, by uses per byte %.3f, by size %.3f' % (part, *row))
