"""Small random hybrid models (files of kind 4), and an independent evaluation of them in NumPy."""
import numpy as np

from synthetic import DeepReference, LargeReference, grid, half, softmax
from synthetic import write_large
from zerodram.large import expert, speeds

UNIT, B = 128, 4  # dimensions of the heads of a recurrence and of the index; branches


def up(n):
    return (n + 31) // 32 * 32


def hybrid(path, seed=0, dim=128, hidden=64, looks=(0, 1, 0, 1), vocab=1024, positions=1024, kv=1, heads=2, head=128, experts=32,
           top=3, rank=32, keys=2, twins=2, asks=2, reach=6, grams=4, place=1, code=(3, 2, 8), text=None, calm=False, share=0):
    """Writes a random hybrid model and returns it. looks: 1 for every layer with an attention. code: every so many bits
    of a row of n-grams are so many numbers, which so many bits choose. The other names are those of synthetic.large and of
    write_large."""
    rng = np.random.default_rng(seed)
    noise = lambda *s: rng.normal(size=s).astype('f')
    length = lambda q: np.sqrt((q.astype('d')**2).sum(0) + 1)
    vector = lambda *s: np.exp(.2 * noise(*s)).astype('f2').astype('f')
    small = lambda *s: (.1 * noise(*s)).astype('f2').astype('f')
    heavy = lambda *s: (noise(*s) / 2).astype('f2').astype('f')

    def matrix(k, n, size):
        w, kind = grid(rng, k, n, wide=0 if calm else .02)
        return w, kind, half(size * (.3 if calm else 1) * np.exp(.3 * noise(n)) / length(w)), half(.1 * noise(n))

    gate = lambda: [vector(B * dim), small(B * dim), vector(B * dim) / 2, small(dim)]

    def layer(i, look):
        wide = heads * head if look else keys * twins * UNIT
        main = (2 * (heads + kv) * head + (asks + 1) * UNIT if look else
                2 * (keys * UNIT + wide) + 2 * up(keys * twins))
        m = [None, matrix(B * dim, up(rank + B), 2), matrix(rank, B * dim, 2), matrix(dim, main, 2), matrix(wide, dim, 1),
             matrix(B * dim, up(rank + B), 2), matrix(rank, B * dim, 2), matrix(dim, up(experts + 1), 3)]
        v = [*gate(), *gate(), vector(wide), small(wide)]
        v += [vector(kv, head), vector(kv, head), vector(UNIT), vector(UNIT)] if look else \
            [heavy(4, 2 * keys * UNIT + wide), (-np.exp(noise(keys * twins) - 1)).astype('f2').astype('f')]
        if grams and i == place:
            m[0] = matrix(grams * 32, (B + 1) * dim, 2)
            v += [vector(B * dim) / 4, heavy(4, B * dim)]
        return dict(looks=look, m=m, half=v)

    def table():
        w, kind = grid(rng, dim, vocab)
        return w, kind, half(np.exp(.3 * noise(vocab)) / length(w)), rng.permutation(vocab)

    g = None
    if grams:
        step, count, window = code
        prime = np.array([211, 223, 227, 229, 233, 239, 241, 251][:grams])
        data = rng.integers(0, 256, (prime.sum(), 32 // count * step // 8), 'u1')
        g = dict(place=place, step=step, count=count, window=window, stop=7, prime=prime, begin=np.append(0, prime.cumsum()[:-1]),
                 factor=[int(x) for x in rng.integers(1, 2**50, 3) * 2 + 1], book=noise(2**window, count),
                 rows=lambda a, b: data[a:b])
    last = [matrix(B * dim, rank, 2), matrix(rank, B * dim, 2), vector(B * dim), small(B * dim)]
    m = dict(kv=kv, heads=heads, head=head, hidden=hidden, eps=1e-6, top=top, count=experts, share=share, theta=1e5,
             speed=speeds(1e5, 64), norm=vector(B * dim) / 2, input=np.exp(.2 * noise(dim)) * 3, table=table(), first=table(),
             often=np.c_[np.random.default_rng(seed + 1).random((len(looks), experts))**4, np.ones(len(looks))],
             layers=[layer(i, x) for i, x in enumerate(looks)],
             hybrid=dict(rank=rank, keys=keys, twins=twins, asks=asks, reach=reach, last=last, grams=g))
    m['experts'] = [(matrix(dim, 2 * hidden, 2), matrix(hidden, dim, 1), small(hidden)) for _ in range(len(looks) * (experts + 1))]
    write_large(path, m, (expert(*e) for e in m['experts']), positions, text)
    return m


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rounded(x):
    return x.astype('f2').astype('d')


class HybridReference(LargeReference):
    """A hybrid model in FP64 with the steps of the engine that round: whole numbers as inputs of the products, bytes for
    what the attention keeps, half precision for what a recurrence keeps."""
    bytes = staticmethod(DeepReference.bytes)
    gone = None

    def __init__(self, m, positions=1024):
        self.m, self.dim, self.heads, self.kv = m, len(m['input']), m['heads'], m['kv']
        angle = np.arange(positions)[:, None] * m['speed']
        self.cos, self.sin = np.cos(angle).astype('f').astype('d'), np.sin(angle).astype('f').astype('d')

    def turn(self, x, t):
        """A query or key whose first 64 numbers turn."""
        return np.append(self.rope(x[:64], t), x[64:])

    def look(self, H, n, z, down, up):
        """The state with size 1, and what the gate says: a number for each of its numbers, and the other outputs."""
        x, rank = np.array([self.unit(h) for h in H]).ravel(), self.m['hybrid']['rank']
        y = self.product(x * n - z, down)
        return x * sigmoid(self.product(silu(y[:rank]), up)), y[rank:]

    def gate(self, H, l, i):
        """The input of a block, and the share of its result that every branch gets."""
        n, z, w, s = l['half'][4 * i:4 * i + 4]
        x, y = self.look(H, n, z, *l['m'][4 * i + 1:4 * i + 3])
        return (x * w).reshape(H.shape).sum(0) - s, 2 * sigmoid(y[:B, None])

    def recurrence(self, l, x, past, t):
        h = self.m['hybrid']
        K, s = h['keys'], h['twins']
        V, C = K * s, (2 + s) * K * UNIT
        y, (conv, rate) = self.product(x, l['m'][3]), l['half'][10:12]
        raw = past.setdefault('raw', [np.zeros(C)] * 3)
        raw.append(rounded(y[:C]))
        u = silu(sum(a * b for a, b in zip(conv.astype('d'), raw[-4:]))).reshape(-1, UNIT)
        q, k, v, z = u[:K], u[K:2 * K], u[2 * K:], y[C:C + V * UNIT].reshape(V, UNIT)
        step, decay = y[C + V * UNIT:][:V], y[C + V * UNIT + up(V):][:V]
        keep = np.exp(rate.astype('d') * np.logaddexp(0, decay))
        S, out = past.setdefault('S', np.zeros((V, UNIT, UNIT))), np.empty((V, UNIT))
        one = lambda a: a / np.sqrt((a * a).sum() + 1e-6)
        for h in range(V):
            a, b = one(q[h // s]) / UNIT**.5, rounded(one(k[h // s]))
            S[h] *= keep[h]
            S[h] += np.outer(b, rounded(sigmoid(step[h]) * (v[h] - b @ S[h])))
            out[h] = self.unit(a @ S[h]) * sigmoid(z[h])
            if t % 32 == 31:
                S[h] = rounded(S[h])
        return out.ravel()

    def attention(self, l, x, past, t):
        hd, H, G, reach, y = self.m['head'], self.heads, self.kv, self.m['hybrid']['reach'], self.product(x, l['m'][3])
        nq, nk, iq, ik = l['half'][10:14]
        n = 2 * (H + G) * hd
        a, index = y[:n].reshape(-1, hd), y[n:].reshape(-1, UNIT)
        K, V, raw, groups = (past.setdefault(k, []) for k in ('K', 'V', 'raw', 'groups'))
        K.append([self.bytes(self.turn(self.unit(a[H + g]) * nk[g], t)) for g in range(G)])
        V.append([self.bytes(a[H + G + g]) for g in range(G)])
        raw.append(rounded(index[-1]))
        if t % 4 == 3:
            groups.append(self.bytes(self.turn(self.unit(np.mean(raw[-4:], 0)) * ik, t - 3)))
        seen = np.ones(t + 1, bool)
        if len(groups) > reach:
            score = sum(np.maximum(0, np.array(groups) @ self.bytes(self.turn(self.unit(i) * iq, t))) for i in index[:-1])
            best = np.lexsort((np.arange(len(score)), -score))[:reach]
            seen[:4 * len(groups)] = np.repeat(np.isin(np.arange(len(groups)), best), 4)
        out = np.empty((H, hd))
        for h in range(H):
            g = h * G // H
            u = self.bytes(self.turn(self.unit(a[h]) * nq[g], t))
            share = softmax(np.where(seen, np.array([row[g] for row in K]) @ u / hd**.5, -np.inf))
            out[h] = share @ np.array([row[g] for row in V]) * sigmoid(a[H + 2 * G + h])
        return out.ravel()

    def crowd(self, i, l, x):
        """The experts."""
        m, E = self.m, self.m['count']
        score = self.product(x, l['m'][7])
        if self.gone is not None:
            score = np.append(np.where(self.gone[i], -np.inf, score[:E]), score[E:])
        best = np.sort(np.lexsort((np.arange(E), -score[:E]))[:m['top']])
        share = softmax(score[best])
        best, share = np.append(best[share >= m['share']], E), np.append(share[share >= m['share']], sigmoid(score[E]))
        y = 0
        for e, s in zip(best, share):
            gate, down, mean = m['experts'][i * (E + 1) + e]
            y = y + s * self.product(self.gated(self.product(x, gate), mean), down)
        return y

    def words(self, ids, t):
        """The numbers that the table of n-grams has for token t."""
        g = self.m['hybrid']['grams']
        one = ids[t - 1] if t else g['stop']
        two = ids[t - 2] if t > 1 and one != g['stop'] else g['stop']
        mixed, out = int(ids[t]) * g['factor'][0] ^ int(one) * g['factor'][1], []
        for h, (p, first) in enumerate(zip(g['prime'].tolist(), g['begin'].tolist())):
            if h == len(g['prime']) // 2:
                mixed ^= int(two) * g['factor'][2]
            bit = np.unpackbits(g['rows'](mixed % p + first, mixed % p + first + 1), bitorder='little')
            for i in range(len(bit) // g['step']):
                code = np.roll(bit, -i * g['step'])[:g['window']]
                out.append(g['book'][(code * 2**np.arange(g['window'])).sum()])
        return np.concatenate(out).astype('d')

    def lexical(self, l, H, words, past):
        y, (pg, pc) = self.product(words, l['m'][0]), l['half'][-2:]
        value = y[H.size:]
        g = np.array([(self.unit(a) * self.unit(b) * c).sum() for a, b, c in zip(*(v.reshape(H.shape) for v in (y[:H.size], H, pg)))])
        g = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(g), 1e-6)), g))[:, None]
        old = past.setdefault('words', [np.zeros(H.shape)] * 9)
        old.append(rounded(g * value / np.sqrt(g * g * (value * value).mean() + self.m['eps'])))
        return H + g * value + silu(sum(w.reshape(H.shape) * old[i] for w, i in zip(pc.astype('d'), (-10, -7, -4, -1))))

    def run(self, ids):
        m = self.m
        w, _, scale, order = m['first']
        place = np.empty(len(order), int)
        place[order] = np.arange(len(order))
        past, out, last = [{} for _ in m['layers']], [], m['hybrid']['last']
        for t, token in enumerate(ids):
            H = np.tile(w[:, place[token]] * m['input'].astype('d') * scale[place[token]], (B, 1))
            for i, l in enumerate(m['layers']):
                if l['m'][0]:
                    H = self.lexical(l, H, self.words(ids, t), past[i])
                x, share = self.gate(H, l, 0)
                v, z = l['half'][8:10]
                y = (self.attention if l['looks'] else self.recurrence)(l, x, past[i], t)
                H = H + share * self.product(y * v - z, l['m'][4])
                x, share = self.gate(H, l, 1)
                H = H + share * self.crowd(i, l, x)
            x, _ = self.look(H, *last[2:], *last[:2])
            out.append((x * m['norm']).reshape(H.shape).sum(0))
        return np.array(out)
