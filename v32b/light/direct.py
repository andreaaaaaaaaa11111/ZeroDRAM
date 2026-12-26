"""direct.py OUT step [lam]: the whole file with lighter experts, without samples. The expert that all tokens use stays as it is."""
import ctypes as C, numpy as np, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from one import S, File, lib
from zerodram.convert import HEADER, FIRST, seal
from zerodram.large import MORE, PAGE, HYBRID_MORE, checksum
lib.zd_lighten.restype = lib.zd_tight.restype = C.c_int64
P = lambda x: C.c_void_p(x.ctypes.data)


def lighten(f, b, step, lam=.5):
    out = np.empty(len(b) + (1 << 20), 'u1')
    n = lib.zd_lighten(C.c_int64(f.D), C.c_int64(f.H), int(f.kind == 3), C.c_float(step), C.c_float(lam), P(b), C.c_int64(len(b)), P(out), C.c_int64(len(out)))
    assert n > 0
    return out[:n].copy()


def tight(f, b):
    out = np.empty(len(b) * 2 + (1 << 20), 'u1')
    n = lib.zd_tight(C.c_int64(f.D), C.c_int64(f.H), int(f.kind == 3), 1, P(b), C.c_int64(len(b)), P(out), C.c_int64(len(out)))
    assert n > 0
    return n


def build(source, target, step, lam=.5, threads=6):
    f, t = File(source), time.time()
    old, new = f.entry, f.entry.copy()
    place = old['at'] & (1 << 43) - PAGE
    size, top = f.h[11], bytearray(os.pread(f.a, FIRST, 0))
    packed, plain = 0, 0

    def job(i):
        b = f.expert(i)
        c = b if i % f.E == f.E - 1 else lighten(f, b, step, lam)
        return c, tight(f, c) if i % 16 == 0 else 0

    with open(target, 'wb') as g, ThreadPoolExecutor(threads) as pool:
        at = int(place[0])
        for x in range(0, at, 1 << 24):
            g.write(os.pread(f.a, min(1 << 24, at - x), x))
        for a in range(0, len(old), 64):
            for i, (x, n) in zip(range(a, len(old)), pool.map(job, range(a, min(a + 64, len(old))))):
                gap = -at % PAGE
                g.write(bytes(gap) + x.tobytes())
                at += gap
                new['at'][i] = at | int(old['at'][i]) & PAGE - 1
                new['bytes'][i], new['check'][i] = len(x), checksum(x)
                at += len(x)
                if n:
                    packed, plain = packed + n, plain + len(x)
        gram = struct.calcsize(HEADER + MORE) + struct.calcsize(HYBRID_MORE[0])
        start = struct.unpack_from('<q', top, gram)[0] if f.kind == 4 else 0
        if start:
            g.write(bytes(-at % PAGE))
            at += -at % PAGE
            struct.pack_into('<q', top, gram, at)
            for x in range(start, size, 1 << 24):
                g.write(os.pread(f.a, min(1 << 24, size - x), x))
            size = at + size - start
        else:
            size = (at + 1024 + PAGE - 1) // PAGE * PAGE
            g.write(bytes(size - at))
        struct.pack_into('<q', top, 88, size)
        g.seek(f.directory)
        g.write(new.tobytes())
        g.truncate(size)
        g.seek(0)
        g.write(top)
    seal(target, f.far, checksum)
    e = lambda x: x['bytes'].sum() / 1e9
    print(f'{target.split("/")[-1]}: {size / 1e9:.3f} GB, experts {e(old):.3f} -> {e(new):.3f} GB, packed x{packed / plain:.4f} = {e(new) * packed / plain:.3f} GB, '
          f'{time.time() - t:.0f} s', flush=True)


if __name__ == '__main__':
    build(S + '/t/hab/plain.zdram', sys.argv[1], float(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else .5)
