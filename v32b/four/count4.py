"""count4.py FOLDER_OF_THE_MODEL OUT.npz [KIND ..]: which experts of V4 every kind of the sample texts wants, with those that are on
the disk (nothing comes from the network). One pass for a kind."""
import ctypes as C, os, sys, time
import numpy as np
os.environ.setdefault('ZD_ROWS', '4096')
import zerodram as zd
from zerodram.core import library
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
T = np.load(S + '/t/four/texts4.npz')
KIND = sys.argv[3:] or 'it en eu ru zh ar code math'.split()
lib = library()
lib.zd_lab_counts.restype = None
def counts():
    a = np.zeros(43 * 257, 'u4')
    lib.zd_lab_counts(C.c_void_p(a.ctypes.data), C.c_int64(len(a)))
    return a.astype('i8')
out = dict(np.load(sys.argv[2])) if os.path.exists(sys.argv[2]) else {}
zd.power('cool')
with zd.Model(sys.argv[1] + '/deepseek-v4-flash.zdram', int(os.environ.get('THREADS', 3)), 16, int(8.5e9)) as m:
    counts()
    for k in KIND:
        test = k.startswith('t.')
        names = [f'{k[2:]}.{i}' for i in (8, 9)] if test else [f'{k}.{i}' for i in range(8)]
        ids = [T[n][:-2].astype('i8') for n in names]
        t, a = time.time(), counts()
        s = [m.session(512) for _ in ids]
        zd.run(list(zip(s, ids)))
        for x in s: x.close()
        c = counts() - a
        out[k], out['n.' + k] = c.astype('i4'), sum(map(len, ids))
        print(k, out['n.' + k], 'tokens, %.1f uses per token, %.0f s' % (c.sum() / out['n.' + k], time.time() - t), flush=True)
        np.savez(sys.argv[2], **out)
