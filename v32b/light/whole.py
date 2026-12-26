"""whole.py OUT name=value ..: the whole file with lighter experts. The expert that all tokens use stays as it is."""
import numpy as np, os, struct, sys, time
from one import S, File, layer, options
from zerodram.convert import HEADER, FIRST, seal
from zerodram.large import MORE, PAGE, HYBRID_MORE, checksum


def build(source, target, o, threads=8, layers=None):
    f, t = File(source), time.time()
    old, new = f.entry, f.entry.copy()
    place = old['at'] & (1 << 43) - PAGE
    order = np.argsort(place, kind='stable')
    assert np.array_equal(order, np.arange(len(order))), 'other order'
    size, top = f.h[11], bytearray(os.pread(f.a, FIRST, 0))
    total = np.zeros(16)
    with open(target, 'wb') as g:
        at = int(place[0])
        for x in range(0, at, 1 << 24):
            g.write(os.pread(f.a, min(1 << 24, at - x), x))
        for l in range(f.layers):
            if layers is None or l in layers:
                b, was, now, rep, _ = layer(f, l, o, threads=threads)
                total += rep.sum(0)
            else:
                b = [f.expert(l * f.E + e) for e in range(f.E - 1)]
            b.append(f.expert(l * f.E + f.E - 1))
            for e, x in enumerate(b):
                i = l * f.E + e
                gap = -at % PAGE
                g.write(bytes(gap))
                g.write(x.tobytes())
                at += gap
                new['at'][i] = at | int(old['at'][i]) & PAGE - 1
                new['bytes'][i], new['check'][i] = len(x), checksum(x)
                at += len(x)
            if l % 8 == 7:
                print(f'layer {l}: {at / 1e9:.2f} GB, error train {total[3] / max(total[2], 1e-9):.5f} test {total[5] / max(total[4], 1e-9):.5f}, '
                      f'{time.time() - t:.0f} s', flush=True)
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
            end = (at + 1024 + PAGE - 1) // PAGE * PAGE
            g.write(bytes(end - at))
            size = end
        struct.pack_into('<q', top, 88, size)
        g.seek(f.directory)
        g.write(new.tobytes())
        g.truncate(size)
        g.seek(0)
        g.write(top)
    seal(target, f.far, checksum)
    e = lambda x: x['bytes'].sum() / 1e9
    print(f'{target}: {size / 1e9:.3f} GB, experts {e(old):.3f} -> {e(new):.3f} GB, {time.time() - t:.0f} s', flush=True)


if __name__ == '__main__':
    a = dict(x.split('=') for x in sys.argv[2:] if '=' in x)
    k = {n: (int if n in ('own', 'fit', 'dither') else float)(v) for n, v in a.items()}
    build(S + '/t/hab/plain.zdram', sys.argv[1], options(**k))
