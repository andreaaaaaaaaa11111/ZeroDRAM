"""A file with the shape of a larger model, to measure memory, reads and speed without its weights. The integers are
blocks of an existing compact file in random order, so they take the same number of bits per weight. What such a file
writes has no meaning.

    shape.py MODEL.zdram OUT.zdram [DIM HIDDEN LAYERS KV VOCAB]

The default is the shape of SmolLM2 1.7B."""
import sys
import time

import numpy as np

import zerodram as zd
from zerodram.convert import VECTORS, write_compact

DIFFERENT = 3  # layers, the others are copies of them


def main(source, out, dim=2048, hidden=8192, layers=24, kv=32, vocab=49152):
    rng, heads = np.random.default_rng(0), dim // 64
    noise = lambda n: rng.normal(size=n).astype('f')

    def half(x):
        """Numbers as the file keeps them."""
        unit = np.float32(np.abs(x).max())
        return (np.asarray(x, 'd') / float(unit)).astype('f2').astype('f') * unit

    def length(q):
        return np.sqrt((q.astype('i4')**2).sum(0, dtype='i8') + 1.)

    with zd.Model(source, 1) as m:

        def blocks(layer, i, shape, k, n):
            """Blocks of 4 inputs x 32 columns keep the rules of the integers and their size."""
            inputs, columns = shape
            x = np.empty((columns // 32, inputs // 4, 32, 4), 'i2')
            if m.dll.zd_unfold(m.h, layer, i, x.ctypes.data):
                raise SystemExit('cannot read ' + source)
            x = x[rng.integers(0, columns // 32, n // 32)][:, rng.integers(0, inputs // 4, k // 4)]
            return x.transpose(1, 3, 0, 2).reshape(k, n)

        def matrix(layer, i, shape, k, n, size):
            q = blocks(layer, i, shape, k, n)
            return q, half(size * np.exp(.2 * noise(n)) / length(q)), half(.05 * noise(n))

        def vector(name):
            if name in ('n1', 'n2', 'ao'):
                return half(np.exp(.2 * noise(dim)))
            return half(.05 * noise(hidden if name == 'zd' else dim))

        def layer(i):
            parts = [matrix(i, 0, (m.dim, (m.heads + 2 * m.kv_heads) * 64), dim, (heads + 2 * kv) * 64, 1.5),
                     matrix(i, 1, (m.dim, m.dim), dim, dim, .5),
                     matrix(i, 2, (m.dim, 2 * m.hidden), dim, 2 * hidden, 1.5),
                     matrix(i, 3, (m.hidden, m.dim), hidden, dim, .5)]
            return dict(m=parts, cache=np.full((kv, 2, 16), 5), **{k: vector(k) for k in VECTORS})

        some = [layer(i * m.layers // DIFFERENT) for i in range(DIFFERENT)]
        q = blocks(-1, 0, (m.dim, m.vocab), dim, vocab)
    start = time.time()
    model = dict(table=(q, half(1 / length(q)), rng.permutation(vocab)), norm=np.exp(.2 * noise(dim)),
                 input=np.exp(.2 * noise(dim)), layers=[some[i % DIFFERENT] for i in range(layers)])
    note = dict(kind='shape', source='random blocks of another model, for measurements: its output has no meaning')
    size = write_compact(out, model, note=note)
    count = layers * (dim * (heads + 2 * kv) * 64 + dim * dim + 3 * dim * hidden) + dim * vocab
    print(f'{count / 1e9:.3f} billion weights, {size / 1e6:.1f} MB, {size * 8 / count:.2f} bits per weight, '
          f'{time.time() - start:.0f} s')


if __name__ == '__main__':
    main(*sys.argv[1:3], *map(int, sys.argv[3:]))
