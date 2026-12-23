"""How many blocks of every kind the matrices have: kinds.py PARTS STATISTICS. For the experts also weighted by their use."""
import pickle
import sys

import numpy as np
import torch

parts, S = sys.argv[1], torch.load(sys.argv[2], mmap=True)
BITS = np.array([2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 7, 9, 11, 13])


def panel(b, p, sections):
    out = np.zeros(16)
    for _ in range(sections):
        c = b[p:p + 32].view('<u2').astype(int)
        out += c
        p += 32 + (c.sum() + 15) // 16 * 16 + int((c * (BITS - 1)).sum()) * 16
    return out


sums = {}
for i in range(0, 48, 6):
    m = pickle.load(open(f'{parts}/{i}.pickle', 'rb'))['m']
    for name, (w, kind, *_) in zip('AOR', m):
        sums[name] = sums.get(name, 0) + np.bincount(kind.ravel(), minlength=32) / kind.size
    sizes, uses = np.load(f'{parts}/{i}.npy'), S['uses', i].numpy()
    uses = uses / uses.sum()
    with open(f'{parts}/{i}.experts', 'rb') as f:
        for e, n in enumerate(sizes):
            b = np.frombuffer(f.read(n), 'u1')
            at = b[16 + 2 * 768:][:(48 + 64) * 4].view('<u4').astype(int) * 16
            m = sum(panel(b, p, 2) for p in at[:48]) / (512 * 48)
            d = sum(panel(b, p, 1) for p in at[48:]) / (192 * 64)
            for name, x in (('M', m), ('D', d)):
                sums[name] = sums.get(name, 0) + x / 128
                sums[name + '*'] = sums.get(name + '*', 0) + x * uses[e]
    sums['size'] = sums.get('size', 0) + sizes.mean() / 1e6
    sums['size*'] = sums.get('size*', 0) + (sizes * uses).sum() / 1e6
for name, x in sums.items():
    x = np.asarray(x) / 8
    if name in 'AOR':
        print(name, 'zero', round(x[0], 3), 't=2', dict(enumerate(np.round(x[2:14], 3), 2)), 't=3', dict(enumerate(np.round(x[18:24], 3), 2)))
    elif 'size' in name:
        print(name, round(float(x), 3), 'MB')
    else:
        print(name, 'zero', round(1 - x.sum(), 3), 't=2', dict(zip(BITS[:7], np.round(x[:7], 3))), 't=3', dict(zip(BITS[7:13], np.round(x[7:13], 3))),
              'more', np.round(x[13:].sum(), 5))
