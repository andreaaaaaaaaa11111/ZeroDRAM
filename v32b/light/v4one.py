"""The one real expert of V4 that is left here: size and harm of every step."""
import ctypes as C, numpy as np, os
lib = C.CDLL(os.environ['ZERODRAM_LIBRARY'])
lib.zd_lighten.restype = lib.zd_tight.restype = C.c_int64
P = lambda x: C.c_void_p(x.ctypes.data)
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
D, H = 4096, 2048
b = np.fromfile(S + '/t/tight/v4.expert', 'u1')
print(len(b), 'bytes, bits per weight %.3f' % (len(b) * 8 / (3 * D * H)), 'units', b[:16].view('f4'))


def run(b, step):
    out = np.empty(len(b) + (1 << 20), 'u1')
    n = lib.zd_lighten(C.c_int64(D), C.c_int64(H), 1, C.c_float(step), C.c_float(.5), P(b), C.c_int64(len(b)), P(out), C.c_int64(len(out)))
    assert n > 0, n
    return out[:n].copy()


def tight(b):
    out = np.empty(len(b) * 2 + (1 << 20), 'u1')
    n = lib.zd_tight(C.c_int64(D), C.c_int64(H), 1, 1, P(b), C.c_int64(len(b)), P(out), C.c_int64(len(out)))
    return n


def numbers(b, part):
    k, n = ((D, 2 * H), (H, D))[part]
    q = np.empty((k, n), 'i2')
    lib.zd_light_numbers(P(b), D, H, 1, part, P(q))
    return q * .25


x = [numbers(b, p) for p in (0, 1)]
print('variance', [float((v**2).mean()) for v in x], 'packed x%.3f' % (tight(b) / len(b)))
for step in (1.25, 1.4, 1.5, 1.6, 1.75, 2., 2.5, 3., 4., 6., 8.):
    c = run(b, step)
    e = [float(((v - numbers(c, p) * step)**2).mean()) for p, v in enumerate(x)]
    m = (2 * e[0] + e[1]) / 3
    print('step %.2f: size x%.3f (packed x%.3f), harm %.3f %.3f, per size saved %.2f' % (step, len(c) / len(b), tight(c) / len(b), *e, m / (1 - len(c) / len(b))), flush=True)
