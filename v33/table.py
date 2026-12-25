"""table.py FILE OUT: how often the experts of a file are used (shares, for V4 43 x 256) and their sizes in memory in MB, as float32."""
import sys

import numpy as np

with open(sys.argv[1], 'rb') as f:
    place = int(np.frombuffer(f.read(320), np.int64)[38])
    f.seek(place)
    e = np.frombuffer(f.read(16 * 43 * 257), np.dtype([('place', '<i8'), ('bytes', '<u4'), ('check', '<u4')])).reshape(43, 257)[:, :256]
often = (e['place'] & 16383).astype('d')
share = np.where(often > 0, 2.0 ** ((often - 16383) / 1024), 0)
size = e['bytes'] / 1e6
print('mean size %.2f MB, by use %.2f MB, all %.1f GB' % (size.mean(), (size * share).sum() / share.sum(), size.sum() / 1e3))
np.concatenate([share.ravel(), size.ravel()]).astype('f').tofile(sys.argv[2])
