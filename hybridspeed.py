"""A model with the sizes of Qwen4-35B-A3B, but few layers and random weights with typical widths, to measure the engine.

    hybridspeed.py OUT.zdram [LAYERS]"""
import itertools
import sys

import numpy as np

S = '/private/tmp/claude-501/s/054643510231/scratchpad'

sys.path[:0] = [S + '/big/hy/tests', S + '/big/hy/python']
from synthetic import PATH, half, ruled  # noqa: E402
from zerodram.large import expert, speeds, write_large  # noqa: E402

out, layers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
rng = np.random.default_rng(0)
D, M, U, B, H, G, HD, K, V, E, RANK, ASKS = 2048, 512, 128, 4, 16, 2, 256, 16, 32, 256, 256, 4


def grid(k, n, mean):
    """Blocks with 2 to 7 bits, `mean` on average."""
    bits = np.clip(np.rint(rng.normal(mean, .9, (k // 4, n // 32))), 2, 7).astype('i8')
    most = np.repeat(np.repeat(1 << bits - 1, 4, 0), 32, 1)
    y = np.clip(np.rint(rng.standard_normal((k, n), 'f') * most / 3 - .5), -most, most - 1)
    q = np.empty((k, n // 32, 32), 'i4')
    x = ruled(y.reshape(k, n // 32, 32)[:, :, PATH].astype('i4'))
    q[:, :, PATH] = np.where(np.repeat(bits == 2, 4, 0)[:, :, None], ((x & 3) + 2) % 4 - 2, x)
    return (2 * (2 * q.reshape(k, n) + 1)).astype('i2'), bits.astype('u1')


def matrix(k, n, size, mean):
    w, kind = grid(k, n, mean)
    c = half(size * np.exp(.3 * rng.normal(size=n)) / np.sqrt((w.astype('f')**2).sum(0) + 1))
    return w, kind, c, half(.1 * rng.normal(size=n))


vector = lambda *s: np.exp(.2 * rng.normal(size=s)).astype('f2').astype('f')
small = lambda *s: (.1 * rng.normal(size=s)).astype('f2').astype('f')
gate = lambda: [vector(B * D), small(B * D), vector(B * D) / 4, small(D)]
gates = lambda: (matrix(B * D, 288, 1, 6), matrix(RANK, B * D, 1, 5.3))


def layer(i):
    look = i % 4 == 3
    wide = H * HD if look else V * U
    m = [None, *gates(), matrix(D, 9856 if look else 12352, 1, 5.5), matrix(wide, D, .5, 6.4), *gates(), matrix(D, 288, 3, 8)]
    v = [*gate(), *gate(), vector(wide), small(wide)]
    v += [vector(G, HD), vector(G, HD), vector(U), vector(U)] if look else [small(4, (2 * K + V) * U) * 5, -vector(V) / 4]
    if i == 1:
        m[0] = matrix(16 * U, 5 * D, 1, 6.3)
        v += [vector(B * D) / 45, small(4, B * D) * 5]
    return dict(looks=look, m=m, half=v)


vocab = 8192
w, kind = grid(D, vocab, 6)
table = w, kind, half(np.exp(.3 * rng.normal(size=vocab)) / np.sqrt((w.astype('f')**2).sum(0))), rng.permutation(vocab)
prime = np.array([100003 + 2 * i for i in range(16)])
data = rng.integers(0, 256, (prime.sum(), 24), 'u1')
g = dict(place=1, step=3, count=2, window=10, stop=7, prime=prime, begin=np.append(0, prime.cumsum()[:-1]), factor=[12345677, 7654321, 987655],
         book=rng.normal(size=(1024, 2)).astype('f'), rows=lambda a, b: data[a:b])
some = [expert(matrix(D, 2 * M, 1, 3.4), matrix(M, D, .3, 4.3), small(M)) for _ in range(8)]
print('bytes of an expert', len(some[0]))
m = dict(kv=G, heads=H, head=HD, hidden=M, eps=1e-6, top=8, count=E, share=.07, speed=speeds(1e7, 64), norm=vector(B * D) / 4,
         input=vector(D), table=table, first=table, layers=[layer(i) for i in range(layers)],
         hybrid=dict(rank=RANK, keys=K, twins=2, asks=ASKS, reach=512, last=[matrix(B * D, RANK, 1, 5), matrix(RANK, B * D, 1, 4.4), vector(B * D), small(B * D)], grams=g))
print(write_large(out, m, itertools.islice(itertools.cycle(some), layers * (E + 1)), 32768), 'bytes')
