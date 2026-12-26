# The same file on another machine: python patch.py FILE blocks.npy         tells which blocks of 64 KiB differ
#                                  python patch.py FILE blocks.npy PATCH    writes them (PATCH.npz: which, bytes)
import sys, os, zlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor
B = 1 << 16
path, want = sys.argv[1], np.load(sys.argv[2])
if len(sys.argv) > 3:
    p = np.load(sys.argv[3])
    with open(path, 'r+b') as f:
        for i, b in zip(p['which'], np.split(p['bytes'], np.cumsum(p['size'])[:-1])):
            f.seek(int(i) * B); f.write(b.tobytes())
n = os.path.getsize(path); N = -(-n // B); f = os.open(path, os.O_RDONLY); have = np.zeros(N, '<u4')
def job(a):
    for i in range(a, min(N, a + 256)): have[i] = zlib.crc32(os.pread(f, B, i * B))
with ThreadPoolExecutor(4) as pool: list(pool.map(job, range(0, N, 256)))
assert len(have) == len(want), (len(have), len(want))
bad = np.flatnonzero(have != want)
print(len(bad), 'of', N, 'blocks differ')
runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1) if len(bad) else []
print(len(runs), 'runs:', ' '.join(f'{r[0]}+{len(r)}' for r in runs[:400]))
