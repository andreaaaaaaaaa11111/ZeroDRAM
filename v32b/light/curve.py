import numpy as np, ctypes as C
from one import S, File, lib
f = File(S + '/t/hab/plain.zdram')
rng = np.random.default_rng(1)
p = lambda x: C.c_void_p(x.ctypes.data)
def rnd(T, lam=.5):
    k, n = T.shape
    q, kind = np.empty((k, n), 'i2'), np.empty((k // 4, n // 32), 'u1')
    lib.zd_light_round(p(np.array(T, 'f4')), k, n, None, C.c_float(lam), p(q), p(kind))
    b = (kind & 15).astype(int)
    return q * .25, (np.where(b > 0, 128 * (b - 1) + 8, 0).sum()) / (k * n), kind
for e in (20 * 257 + 3, 20 * 257 + 100):
    b = f.expert(e)
    for part, (k, n) in enumerate(((f.D, 2 * f.H), (f.H, f.D))):
        q = np.empty((k, n), 'i2')
        lib.zd_light_numbers(p(b), f.D, f.H, 0, part, p(q))
        W1 = q * .25
        W = W1 + np.where(W1 == 0, rng.normal(0, .6, W1.shape), rng.uniform(-.75, .75, W1.shape))
        s2 = (W**2).mean()
        print('expert', e, 'part', part, 'var %.3f, of the file %.3f, zeros %.3f' % (s2, (W1**2).mean(), (W1 == 0).mean()))
        for g in (1, 1.2, 1.5, 2):
            for name, X in (('continuous', W), ('file', W1)):
                v, bits, kind = rnd(X / g)
                d = ((v * g - X)**2).mean()
                h = np.bincount(kind.ravel(), minlength=32) / kind.size
                print('  %-10s step %.1f: %.3f bits, error %.4f = %.4f of the variance (limit %.4f), kinds %s' % (name, g, bits, d, d / s2, 2**(-2 * bits),
                      ' '.join('%d:%.2f' % (i, x) for i, x in enumerate(h) if x > .005)))
