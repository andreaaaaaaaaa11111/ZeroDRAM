"""shares4.py: how often texts of every kind use every expert of V4. English, code and mathematics from what the original has chosen for the
texts of its statistics, the others from counts on this Mac, where only the experts on the disk could be chosen. Writes files like
MODEL.uses for inc.py."""
import os, struct, sys
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path[:0] = [S + '/t/sv4', S + '/t/four']
os.environ.setdefault('ZERODRAM_LIBRARY', S + '/big/lightbuild3/libzerodram.dylib')
import pt
import alloc4 as A
MATH = [4, 8, 9, 10, 12, 13, 14, 17, 18, 22, 25, 26, 28, 30, 36, 38, 41, 42, 47, 50, 53, 57, 58, 60]
CODE = [1, 15, 24, 32, 37, 39, 62]
OTHER = [16, 33, 34, 51]
ENGLISH = [i for i in range(64) if i not in MATH + CODE + OTHER]
KIND = dict(en=ENGLISH, code=CODE, math=MATH, other=OTHER)
E, n = 257, 43 * 257
def routes():
    K = pt.load(S + '/t/sv4/sv4.pt')
    R = np.stack([np.asarray(K['routes', l]) for l in range(43)]).reshape(43, 64, 1024, 6)
    out = {}
    for k, rows in KIND.items():
        c = np.stack([np.bincount(R[l, rows].ravel(), minlength=E) for l in range(43)]).ravel().astype('f8')
        out[k] = c, len(rows) * 1024
    out['all'] = sum(out[k][0] for k in KIND), 65536
    return out
def there(path=S + '/t/v4new/deepseek-v4-flash.zdram.part', unit=16384):
    """Which experts are on the disk."""
    total = 114057232384
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        f.seek(-(-total // unit) * unit)
        bits = np.unpackbits(np.frombuffer(f.read(size - unit - f.tell()), 'u1'), bitorder='little')
    at = (A.f.entry['at'] & (1 << 43) - 16384).astype('i8')
    return bits[at // unit].astype(bool)
if __name__ == '__main__':
    r = routes()
    c, t = r['all']
    own = np.arange(n) % E == E - 1
    c[own] = t
    x, u = c / t, A.usual
    print('the file against the routes: largest difference of the shares %.5f, correlation of logs %.4f' %
          (np.abs(x - u)[~own].max(), np.corrcoef(np.log(x + 1e-4)[~own], np.log(u + 1e-4)[~own])[0, 1]))
    cos = lambda a, b: (a * b)[~own].sum() / np.sqrt((a * a)[~own].sum() * (b * b)[~own].sum())
    z = dict(np.load(S + '/t/four/counts.npz')) if os.path.exists(S + '/t/four/counts.npz') else {}
    here = sum(z[k] for k in 'it eu ru zh'.split()) > 0  # what was on the disk then
    print('experts here %.3f, of the uses %.3f' % (here[~own].mean(), u[here & ~own].sum() / u[~own].sum()))
    share = {k: (r[k][0] / r[k][1], r[k][1]) for k in ('en', 'code', 'math')}
    for k in 'it eu ru zh ar'.split():
        if k not in z: continue
        x, t = z[k] / z['n.' + k], int(z['n.' + k])
        # The experts that are not here had no chance: for them the usual share. The others got what would have been theirs.
        lost = u[~here & ~own].sum() / u[~own].sum()
        x = np.where(here, x * (1 - lost), u)
        share[k] = x, t
    for k, (x, t) in share.items():
        x = np.where(own, 1, x)
        print('%-5s tokens %6d  like it %.3f  en %.3f  code %.3f  math %.3f  usual %.3f' % (k, t, *(cos(x, share[j][0]) if j in share else np.nan for j in ('it', 'en', 'code', 'math')), cos(x, u)))
        with open(f'{S}/t/kinds/v4/{k}.zdram.uses', 'wb') as f:
            f.write(struct.pack('<8s2qd', b'ZDUSES01', 114057232384, n, t) + (x * t).astype('<f4').tobytes())
