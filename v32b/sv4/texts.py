"""texts.py: which texts the statistics of V4 come from. Its first layers choose their experts by a table of the token, so what was
chosen there tells the tokens."""
import os, struct, sys
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/t/sv4')
import pt
from zerodram.large import DEEP_MORE, DEEP_LAYER, MORE
from zerodram.convert import HEADER, FIRST
path = sys.argv[1]
a = os.open(path, os.O_RDONLY)
top = os.pread(a, FIRST, 0)
deep = struct.unpack_from(DEEP_MORE, top, struct.calcsize(HEADER) + struct.calcsize('<' + MORE))
n = struct.calcsize(DEEP_LAYER)
V = 129280
K = pt.load(S + '/t/sv4/sv4.pt')
hashed = {}
for l in range(43):
    at = struct.unpack(DEEP_LAYER, os.pread(a, n, deep[0] + l * n))[-3]
    if at: hashed[l] = np.frombuffer(os.pread(a, V * 6, at), 'u1').reshape(V, 6)
print('layers with a table:', list(hashed))
key = lambda t: np.concatenate([np.sort(x, -1) for x in t], -1)
table = {}
for i, k in enumerate(key(list(hashed.values()))): table.setdefault(k.tobytes(), []).append(i)
print('tokens %d, different choices %d' % (V, len(table)))
got = key([np.asarray(K['routes', l]) for l in hashed])
ids = np.array([table.get(k.tobytes(), [-1])[0] for k in got])
print('found %.4f, alone %.4f' % ((ids >= 0).mean(), np.mean([len(table.get(k.tobytes(), [])) == 1 for k in got])))
np.save(S + '/t/sv4/ids.npy', ids)
