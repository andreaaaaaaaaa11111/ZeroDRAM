"""check4.py N: packs N real experts of V4 that are on the disk, unpacks them, and compares every byte. Estimates the size of the copy."""
import os, sys, time
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
os.environ['ZERODRAM_LIBRARY'] = S + '/big/cardbuild2/libzerodram.dylib'
sys.path[:0] = [S + '/big/card/python', S + '/t/four']
import numpy as np, alloc4 as A, shares4 as H
from zerodram.core import library
here = H.there(); at = (A.f.entry['at'] & (1 << 43) - 16384).astype('i8'); n = A.f.entry['bytes'].astype('i8')
r = np.random.default_rng(3); pick = r.choice(np.flatnonzero(here), int(sys.argv[1]), replace=False)
out, back = np.empty(20 << 20, 'u1'), np.empty(20 << 20, 'u1')
same = a = b = 0; t = time.time(); ratio = []
with open(S + '/t/v4new/deepseek-v4-flash.zdram.part', 'rb') as f:
    for e in pick:
        f.seek(at[e]); x = np.frombuffer(f.read(n[e]), 'u1')
        k = library().zd_tight(A.f.D, A.f.H, 1, 1, x.ctypes.data, len(x), out.ctypes.data, len(out))
        m = library().zd_tight(A.f.D, A.f.H, 1, 0, out.ctypes.data, k, back.ctypes.data, len(back))
        same += m == len(x) and (back[:m] == x).all(); a += len(x); b += k; ratio.append(k / len(x))
print('%d of %d experts come back with the same bytes; packed %.4f (%.3f to %.3f) of their size, the whole file about %.1f GB, %.0f s' % (
    same, len(pick), b / a, min(ratio), max(ratio), (A.BASE + n.sum() * b / a) / 1e9, time.time() - t))
