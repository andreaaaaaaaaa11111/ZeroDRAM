"""Which matrices of finished parts does the packing refuse? range.py PARTS [OTHER PARTS, whose layers replace them]"""
import pickle, sys, os
import numpy as np
ORDER = 4 * (np.arange(32) & 7) + (np.arange(32) >> 3)
for i in range(1000):
    f = f'{sys.argv[1]}/{i}.pickle'
    if not os.path.exists(f):
        break
    for name, (w, kind, *_) in zip('AOMD', pickle.load(open(f, 'rb'))['m']):
        k, n = w.shape
        long = np.abs(w.astype('i4')).sum(0) * 255. / 2**31
        b = np.repeat(kind, 4, 0)[:, :, None]
        z = w.reshape(k, n // 32, 32)[:, :, ORDER]
        y = (z // np.where(b >> 4 > 0, 3, 2) - 1) >> 1
        low = y & 1
        path = np.roll(low, 1, 2) ^ np.roll(low, -2, 2) ^ np.roll(low, -3, 2)
        right = (((y >> 1 & 1) == path) | (b == 0)).all()
        if long.max() >= .9 or not right:
            print(i, name, w.shape, f'longest column {long.max():.3f}, {(long >= 1).sum()} too long, path {right}, bits up to {(kind & 15).max()}', flush=True)
print('layers', i)
