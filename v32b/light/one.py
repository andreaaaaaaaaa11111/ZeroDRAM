"""one.py LAYERS name=value ..: rounds the experts of some layers again and prints bits and errors."""
import ctypes as C, numpy as np, struct, sys, os, time
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/t/light')
from notes import TRAIN, TEST, T
from zerodram.convert import HEADER, FIRST
from zerodram.large import MORE, PAGE, checksum
lib = C.CDLL(os.environ['ZERODRAM_LIBRARY'])


class Options(C.Structure):
    _fields_ = [(k, C.c_float) for k in ('step', 'lam', 'damp', 'pull', 'prior')] + [(k, C.c_int) for k in ('own', 'fit', 'dither')] + \
        [('limit', C.c_float)]


def options(**k):
    o = dict(step=1.5, lam=.5, damp=.1, pull=.3, prior=1024, own=1, fit=1, dither=0, limit=0) | k
    return Options(**o)


class File:
    def __init__(self, path):
        self.a = os.open(path, os.O_RDONLY)
        top = os.pread(self.a, FIRST, 0)
        self.h, more = struct.unpack_from(HEADER, top), struct.unpack_from('<' + MORE, top, struct.calcsize(HEADER))
        self.kind, self.storage, self.layers, self.D, self.H = self.h[2:7]
        self.E = more[1] + 1
        self.far, self.directory = more[3], more[8]
        self.entry = np.frombuffer(os.pread(self.a, 16 * self.layers * self.E, self.directory), [('at', '<i8'), ('bytes', '<u4'), ('check', '<u4')])

    def expert(self, i):
        e = self.entry[i]
        return np.frombuffer(os.pread(self.a, int(e['bytes']), int(e['at']) & (1 << 43) - PAGE), 'u1')


def tap(l, D, folder=S + '/t/light/tap'):
    count = np.fromfile(f'{folder}/n{l}', 'i4').reshape(-1, 2)
    codes = np.fromfile(f'{folder}/c{l}', 'u1').reshape(-1, D)
    s = np.fromfile(f'{folder}/s{l}', 'f4').reshape(-1, 2)
    u = np.fromfile(f'{folder}/u{l}', [('row', 'i4'), ('expert', 'i4'), ('share', 'f4')])
    start = np.concatenate([[0], np.cumsum(count[:, 0])])[:-1]
    row = u['row'] + np.repeat(start, count[:, 1])
    order = np.lexsort((row, u['expert']))
    return codes, s[:, 0].copy(), s[:, 1].astype('i4'), row[order].astype('i4'), u['expert'][order], u['share'][order].copy()


def layer(f, l, o, pick=None, threads=8, n=None, train=None):
    codes, scale, zero, row, expert, share = tap(l, f.D)
    train = train or sum(len(T[k]) for k in TRAIN)
    pick = np.arange(f.E - 1) if pick is None else np.asarray(pick)
    E = len(pick)
    b = [f.expert(l * f.E + e) for e in pick]
    lists = [np.flatnonzero(expert == e) for e in pick]
    first = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype('i4')
    at = np.concatenate(lists) if E else np.zeros(0, 'i8')
    r, s = np.ascontiguousarray(row[at], 'i4'), np.ascontiguousarray(share[at], 'f4')
    ptr = (C.c_void_p * E)(*[x.ctypes.data for x in b])
    room = max(len(x) for x in b) + 65536
    out, size, rep = np.empty((E, room), 'u1'), np.zeros(E, 'i8'), np.zeros((E, 16))
    p = lambda x: C.c_void_p(x.ctypes.data)
    bad = lib.zd_light(ptr, E, f.D, f.H, int(f.kind == 3), p(codes), p(scale), p(zero), len(codes), train, p(first), p(r), p(s),
                       C.byref(o), threads, p(out), C.c_int64(room), p(size), p(rep))
    if bad:
        raise RuntimeError(f'expert {bad}')
    return [out[i, :size[i]].copy() for i in range(E)], np.array([len(x) for x in b]), size, rep, np.diff(first)


if __name__ == '__main__':
    f = File(S + '/t/hab/plain.zdram')
    a = dict(x.split('=') for x in sys.argv[2:] if '=' in x)
    pick = eval(a.pop('pick', 'None'))
    k = {n: (int if n in ('own', 'fit', 'dither') else float)(v) for n, v in a.items()}
    for l in eval(sys.argv[1]):
        t = time.time()
        _, old, new, rep, uses = layer(f, l, options(**k), pick)
        w = 3 * f.D * f.H * len(old)
        q = rep.sum(0)
        print('layer %2d %s: %.3f -> %.3f bits (%.3f); error train %.4f test %.4f, products %.4f %.4f, units %.4f %.4f; uses median %d; %.1f s' % (
            l, ' '.join(f'{n}={v:g}' for n, v in k.items()), old.sum() * 8 / w, new.sum() * 8 / w, new.sum() / old.sum(),
            q[3] / q[2], q[5] / q[4], q[9] / q[8], q[13] / q[12], q[11] / q[10], q[15] / q[14], np.median(uses), time.time() - t), flush=True)
