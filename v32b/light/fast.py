import ctypes as C, numpy as np, os, time
from one import S, File, lib
lib.zd_lighten.restype = lib.zd_light_slow.restype = lib.zd_tight.restype = C.c_int64
P = lambda x: C.c_void_p(x.ctypes.data)
f = File(S + '/t/hab/plain.zdram')


def run(g, b, step):
    out = np.empty(len(b) + (1 << 20), 'u1')
    t = time.thread_time()
    n = g(C.c_int64(f.D), C.c_int64(f.H), 0, C.c_float(step), C.c_float(.5), P(b), C.c_int64(len(b)), P(out), C.c_int64(len(out)))
    t = time.thread_time() - t
    assert n > 0, n
    return out[:n].copy(), t


def numbers(b, part):
    k, n = ((f.D, 2 * f.H), (f.H, f.D))[part]
    q = np.empty((k, n), 'i2')
    lib.zd_light_numbers(P(b), f.D, f.H, 0, part, P(q))
    return q * .25


for step in [float(x) for x in os.environ.get("STEPS", "1.5 2").split()] if __name__ == "__main__" else ():
    for name, g in (('all ways', lib.zd_light_slow), ('fast', lib.zd_lighten)):
        size = old = t = 0
        err, big = np.zeros(2), np.zeros(2)
        for e in range(20 * 257, 20 * 257 + 6):
            b = f.expert(e)
            c, s = run(g, b, step)
            old, size, t = old + len(b), size + len(c), t + s
            for part in 0, 1:
                x, y = numbers(b, part), numbers(c, part) * step
                err[part] += ((x - y)**2).mean() / 6
                big[part] += (x**2).mean() / 6
        print('step %.2f %-8s: size x%.4f, error %.5f %.5f (of %.3f %.3f), %.1f million weights per second and thread' % (
            step, name, size / old, *(err), *big, 6 * 3 * f.D * f.H / t / 1e6), flush=True)
