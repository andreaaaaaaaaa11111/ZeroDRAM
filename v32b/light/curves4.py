"""How size (packed) and harm of a step depend on the bits of an expert of V4: some of those that have arrived."""
import ctypes as C, numpy as np, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('ZERODRAM_LIBRARY', '/private/tmp/claude-501/s/054643510231/scratchpad/big/lightbuild3/libzerodram.dylib')
from one import S, File, lib
PATH, UNIT = S + '/t/v4new/deepseek-v4-flash.zdram.part', 16384
STEPS = (1., 1.5, 1.75, 2., 2.5, 3., 4., 6., 8.)
lib.zd_lighten.restype = lib.zd_tight.restype = C.c_int64
P = lambda x: C.c_void_p(x.ctypes.data)


def arrived(f):
    size = os.fstat(f.a).st_size
    magic, total, limit = struct.unpack('<8s2q', os.pread(f.a, 24, size - UNIT))
    start = -(-total // UNIT) * UNIT
    bits = np.unpackbits(np.frombuffer(os.pread(f.a, size - UNIT - start, start), 'u1'), bitorder='little')
    at = (f.entry['at'] & (1 << 43) - UNIT) // UNIT
    n = -(-f.entry['bytes'].astype('i8') // UNIT)
    c = np.concatenate([[0], np.cumsum(bits)])
    return c[at + n] - c[at] == n


def numbers(f, b, part):
    k, n = ((f.D, 2 * f.H), (f.H, f.D))[part]
    q = np.empty((k, n), 'i2')
    lib.zd_light_numbers(P(b), f.D, f.H, 1, part, P(q))
    return q * np.float32(.25)


if __name__ == '__main__':
    f = File(PATH)
    size = f.entry['bytes'].astype(float)
    bits = size * 8 / (3 * f.D * f.H)
    there = arrived(f)
    n = int(sys.argv[1])
    rng = np.random.default_rng(5)
    ok = np.flatnonzero(there & (np.arange(len(size)) % f.E != f.E - 1))
    print('%d experts are here, %.1f GB. bits of all %s, of these %s' % (len(ok), size[ok].sum() / 1e9, np.quantile(bits, [0, .05, .25, .5, .75, .95, 1]).round(2), np.quantile(bits[ok], [0, .05, .25, .5, .75, .95, 1]).round(2)))
    # spread over the bits
    o = ok[np.argsort(bits[ok])]
    pick = np.sort(o[np.unique(np.linspace(0, len(o) - 1, n).astype(int))])
    t = time.time()

    def job(e):
        b = f.expert(int(e)).copy()
        old = [numbers(f, b, p) for p in (0, 1)]
        out, cpu = [], [0, 0]
        for step in STEPS:
            c = np.empty(len(b) + (1 << 20), 'u1')
            a = time.thread_time()
            m = lib.zd_lighten(C.c_int64(f.D), C.c_int64(f.H), 1, C.c_float(step), C.c_float(.5), P(b), C.c_int64(len(b)), P(c), C.c_int64(len(c))) if step > 1 else len(b)
            if step == 1: c[:m] = b
            x = time.thread_time()
            d = np.empty(len(b) * 2 + (1 << 20), 'u1')
            k = lib.zd_tight(C.c_int64(f.D), C.c_int64(f.H), 1, 1, P(c), C.c_int64(m), P(d), C.c_int64(len(d)))
            cpu[0] += x - a; cpu[1] += time.thread_time() - x
            h = [((v - numbers(f, c[:m], p) * step)**2).mean() for p, v in enumerate(old)] if step > 1 else [0, 0]
            out.append((m / len(b), k / len(b), (2 * h[0] + h[1]) / 3))
        return out, cpu

    with ThreadPoolExecutor(int(os.environ.get('THREADS', 3))) as pool:
        r = list(pool.map(job, pick))
    cpu = np.array([x[1] for x in r])
    r = np.array([x[0] for x in r])
    np.savez('curves4.npz', bits=bits[pick], r=r, steps=STEPS)
    b = bits[pick]
    print('%.0f s; per expert: lighten %.3f s, pack %.3f s' % (time.time() - t, cpu[:, 0].mean() / 8, cpu[:, 1].mean() / 9))
    print('bits    n ' + ' '.join('%17g' % s for s in STEPS))
    for lo, hi in zip([0, .75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.5, 5.5], [.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.5, 5.5, 9]):
        m = (b >= lo) & (b < hi)
        if m.sum():
            print('%.2f %4d ' % (b[m].mean(), m.sum()) + ' '.join('%5.3f/%5.3f/%5.2f' % tuple(x) for x in r[m].mean(0)))
