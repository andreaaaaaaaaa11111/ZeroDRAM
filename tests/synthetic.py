"""Small random models of all kinds, and an independent evaluation of them in NumPy."""
import os
import numpy as np

from zerodram import convert as cv
from zerodram.convert import NAMES
from zerodram.large import BOUND, BOUNDED, FOURS, RAW, SINKS, STEEP, expert, repack, speeds
from zerodram.large import write_large as write_plain
from zerodram.text import characters, harmony, named, section


PACKED = os.environ.get('ZERODRAM_STORAGE') == '1'  # all test models with many experts have packed ones


def write_large(path, m, experts=(), positions=32768, text=None):
    write_plain(path, m, experts, positions, text)
    if PACKED and m['top'] and not m.get('ways', 0) & FOURS:  # not in its place: the smallest experts get larger
        plain = os.fspath(path) + '.plain'
        os.replace(path, plain)
        repack(plain, path)
        os.remove(plain)


def tokenizer(rng, vocab=1024, missing=5, modern=False, frames=()):
    """A random byte-level BPE vocabulary with the numbering of SmolLM2, without `missing` of the bytes. modern: with
    the numbering and the rules of Qwen 2. frames: with another chat format and the tokens for it, see `named`.

    Returns the section for the file, the token texts and the merges."""
    special = [] if modern else ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<extra>']
    value = characters()
    gone = set(rng.permutation(np.arange(128, 256))[:missing].tolist())
    single = [c for c in sorted(value, key=value.get) if value[c] not in gone]
    texts, merges = special + single, []
    first = len(special)
    vocab -= 30 if modern else 0  # some numbers have no token
    common = [first + i for i, c in enumerate(single) if 32 <= value[c] < 127]
    seen = set(texts)

    def part():
        if rng.random() < .6 or len(texts) < 300:
            return texts[int(rng.choice(common))]
        return texts[int(rng.integers(first + len(single), len(texts)))]

    while len(texts) < vocab:
        a, b = part(), part()
        if a + b not in seen and len(a + b) < 40:
            merges.append((a, b))
            texts.append(a + b)
            seen.add(a + b)
    if modern:
        names = [(vocab + i, x, i < 3) for i, x in enumerate(('<|endoftext|>', '<|im_start|>', '<|im_end|>', '<extra>'))]
        if frames:
            names += [(vocab + 4 + i, x, i < 2) for i, x in enumerate(('<think>', '</think>', '<｜User｜>', '<｜Assistant｜>'))]
        return named(texts, merges, names, vocab + 1, vocab + 2, frames=frames), texts, merges
    template = "{{'<|im_start|>system\nBe brief.<|im_end|>' if x}} message['role']"
    return section(texts, merges, set(range(first)), 1, 2, template), texts, merges


def harmonic(path, rng, vocab=1024, more=()):
    """A model with the chat of gpt-oss. After every message it writes `xy` and the tokens `more`, no token twice, first as
    thoughts and then as the answer."""
    code = {b: c for c, b in characters().items()}
    more = [''.join(code[b] for b in w.encode()) for w in more]
    single = sorted(characters(), key=characters().get)
    words = [*'xy', 'assistant', 'final', *(w for w in more if len(w) > 1)]
    names = ['<|return|>', '<|channel|>', '<|start|>', '<|end|>', '<|message|>']
    texts, merges = single + words[2:], [None] * len(words[2:])
    names = [(len(texts) + i, x, True) for i, x in enumerate(names)]
    number = {x: i for i, x in enumerate(texts)} | {x: i for i, x, _ in names}
    after, way = np.arange(vocab), [number[x] for x in ('<|message|>', *'xy', *more, '<|end|>', '<|start|>', 'assistant', '<|channel|>', 'final')]
    after[way] = np.roll(way, -1)
    large(path, seed=int(rng.integers(99)), layers=1, experts=0, calm=True, after=after, vocab=vocab,
          text=named(texts, merges, names, frames=harmony(), rules=4))
    return number


PATH = np.array([4 * (i % 8) + i // 8 for i in range(32)])  # columns of a panel in the order of the trellis


def ruled(x):
    """The second bit of a number follows from the lowest bits of its neighbours in the order of the trellis."""
    odd = x & 1
    return x & ~2 | (np.roll(odd, 1, -1) ^ np.roll(odd, -2, -1) ^ np.roll(odd, -3, -1)) << 1


def trellis(rng, k, n, zeros=.1, wide=.02):
    """Trellis integers in blocks of 4 inputs x 32 columns with widths 0 to 12. Some blocks have only -2 to 1."""
    width = rng.integers(2, 9, (k // 4, n // 32))
    width[rng.random(width.shape) < zeros] = 0
    hit = (rng.random((k // 4, 1)) < .1) & (rng.random(width.shape) < wide * 10)
    width[hit] = rng.integers(9, 13, hit.sum())
    b = np.repeat(np.repeat(width, 4, 0), 32, 1)
    q = np.floor((rng.random((k, n)) + rng.random((k, n)) - 1) * 2.**(b - 1)).astype('i4')
    q[b == 0] = 0
    x = ruled(q.reshape(k, n // 32, 32)[:, :, PATH])
    tiny = rng.random((k // 4, n // 32)) < .1
    x = np.where(np.repeat(tiny, 4, 0)[:, :, None], ((x & 3) + 2) % 4 - 2, x)
    q = np.empty((k, n // 32, 32), 'i4')
    q[:, :, PATH] = x
    return q.reshape(k, n)


def ties(h):
    """States without their second half: tokens of the third quarter of the vocabulary score exactly like those of the
    first, but their rows have other norms, so their bounds come in another order."""
    h = h.copy()
    h[:, h.shape[1] // 2:] = 0
    return h


def half(x):
    """Numbers as the file keeps them."""
    unit = 2.**np.floor(np.log2(np.abs(x).max()))
    return (np.asarray(x, 'd') / unit).astype('f2').astype('f') * np.float32(unit)


def compact(path, seed=0, dim=192, hidden=256, layers=3, vocab=1024, positions=512, kv=1, calm=False, small=True,
            text=None, theta=1e5, idle=0):
    """Writes a random compact model and returns it. calm: no wide blocks and small layer outputs, so one flipped
    rounding stays small. idle: so many more layers that add nothing. They take time and change no result."""
    rng = np.random.default_rng(seed)
    noise = lambda *s: rng.normal(size=s).astype('f')
    length = lambda q: np.sqrt((q.astype('d')**2).sum(0) + 1)

    def matrix(k, n, size):
        q = trellis(rng, k, n, wide=0 if calm else .02)
        return q, half(size * (.3 if calm else 1) * np.exp(.3 * noise(n)) / length(q)), half(.1 * noise(n))

    def vector(name):
        x = np.exp(.2 * noise(dim)) if name in ('n1', 'n2', 'ao') else .1 * noise(hidden if name == 'zd' else dim)
        return x.astype('f2').astype('f')

    def layer():
        m = [matrix(dim, dim + 2 * kv * 64, 2), matrix(dim, dim, 1), matrix(dim, 2 * hidden, 2), matrix(hidden, dim, 1)]
        return dict(m=m, **{k: vector(k) for k in cv.VECTORS}, cache=rng.integers(2, 9, (kv, 2, 16)))

    parts = [layer() for _ in range(layers)]
    q = trellis(rng, dim, vocab)
    scale, t = np.exp(.3 * noise(vocab)) / length(q), vocab // 4
    q[:dim // 2, 2 * t:3 * t] = q[:dim // 2, :t]  # see ties()
    q[:, 3 * t:] = q[:, t:2 * t]
    scale[2 * t:3 * t] = scale[:t]
    scale[3 * t:] = scale[t:2 * t] * 1.002
    m = dict(table=(q, half(scale), rng.permutation(vocab)), norm=np.exp(.2 * noise(dim)),
             input=np.exp(.2 * noise(dim)) * 3, layers=parts, theta=theta)
    for _ in range(idle):
        parts.append(layer())
        for i in 1, 3:
            q, size, bias = parts[-1]['m'][i]
            parts[-1]['m'][i] = 0 * q, size, 0 * bias
    cv.write_compact(path, m, positions, small=small, text=text)
    return m


def grid(rng, k, n, zeros=.1, wide=.02):
    """Numbers t*(2y+1) in blocks with their own t (2 or 3) and width of y, and the kinds of the blocks."""
    y = trellis(rng, k, n, 0, wide)
    most = np.maximum(y, -y - 1).reshape(k // 4, 4, n // 32, 32).max((1, 3))
    bits = np.maximum(2, np.ceil(np.log2(most + 1)).astype(int) + 1)
    three = (rng.random(bits.shape) < .4) & (bits < 8)
    kind = bits | three << 4
    kind[rng.random(bits.shape) < zeros] = 0
    full = lambda a: np.repeat(np.repeat(a, 4, 0), 32, 1)
    return np.where(full(kind) > 0, (2 + full(three)) * (2 * y + 1), 0).astype('i2'), kind.astype('u1')


# Large models of all kinds.
SHAPES = (dict(experts=0, two=False), dict(experts=0, kv=2, heads=4), dict(share=.15),
          dict(experts=64, top=8, kv=2, heads=4, dim=256, two=False),
          dict(head=64, heads=6, kv=3, experts=96, top=2, share=.35),
          dict(head=64, heads=8, ways=RAW | BOUNDED | FOURS | SINKS, window=40), dict(ways=RAW, window=7),
          dict(ways=FOURS | SINKS, share=.1))
NUMBER = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12])  # what the codes of 4 bits stand for


def large(path, seed=0, dim=192, hidden=128, layers=3, vocab=1024, positions=512, kv=1, heads=2, head=128, experts=32,
          top=4, two=True, text=None, theta=1e6, calm=False, share=0, ways=0, window=0, after=None):
    """Writes a random large model and returns it. experts 0: ordinary layers. two: another table for the input. share: the
    smallest one of an expert that is not left out. ways, window: see `write_large`. after: a permutation, the token that most
    probably comes after every token."""
    rng = np.random.default_rng(seed)
    noise = lambda *s: rng.normal(size=s).astype('f')
    length = lambda q: np.sqrt((q.astype('d')**2).sum(0) + 1)
    vector = lambda *s: np.exp(.2 * noise(*s)).astype('f2').astype('f')
    small = lambda n: (.1 * noise(n)).astype('f2').astype('f')

    def matrix(k, n, size):
        w, kind = grid(rng, k, n, wide=0 if calm else .02)
        return w, kind, half(size * (.3 if calm else 1) * np.exp(.3 * noise(n)) / length(w)), half(.1 * noise(n))

    def exact(k, n, size):
        """Weights of 4 bits. Some columns have a wide range."""
        code = rng.integers(0, 16, (n, k), 'u1')
        power = rng.integers(0, 11 if not calm and n > 32 else 3, (n, k // 32), 'u1')
        power[32:] = np.minimum(power[32:], 3)
        w = (NUMBER[code] << np.repeat(power, 32, 1)).T.astype('i2')
        return w, (code, power), half(size * (.3 if calm else 1) * np.exp(.3 * noise(n)) / length(w)), half(.1 * noise(n))

    def layer():
        m = [matrix(dim, (heads + 2 * kv) * head, 2), matrix(heads * head, dim, 1)]
        m += [matrix(dim, experts, 3)] if experts else [matrix(dim, 2 * hidden, 2), matrix(hidden, dim, 1)]
        return dict(m=m, n1=vector(dim), z1=small(dim), n2=vector(dim), z2=small(dim), ao=vector(heads * head),
                    zo=small(heads * head), **({} if ways & RAW else dict(nq=vector(kv, head), nk=vector(kv, head))),
                    cache=rng.integers(2, 9, (kv, 2 * head // 64, 16)), **({} if experts else dict(zd=small(hidden))),
                    **(dict(sink=(2 * noise(heads)).astype('f2').astype('f')) if ways & SINKS else {}))

    def table():
        w, kind = grid(rng, dim, vocab)
        return w, kind, half(np.exp(.3 * noise(vocab)) / length(w)), rng.permutation(vocab)

    m = dict(kv=kv, heads=heads, head=head, hidden=hidden, theta=theta, speed=speeds(theta, head), eps=1e-6,
             ways=ways, window=window, top=top if experts else 0, count=experts, share=share, often=rng.random((layers, experts))**4, norm=np.exp(.2 * noise(dim)), input=np.exp(.2 * noise(dim)) * (3 if after is None else 100), table=table(),
             first=table() if two else None, layers=[layer() for _ in range(layers)])
    w, kind, scale, _ = m['table']
    if after is not None:
        w, kind, _, order = m['first']
        m['first'] = w, kind, half(1 / length(w)), order
        m['table'] = *m['first'][:3], np.asarray(after)[order]
        w, kind, scale = (x.copy() for x in m['table'][:3])  # what follows changes nothing
    t = vocab // 4  # see ties()
    w[:dim // 2, 2 * t:3 * t], kind[:dim // 8, t // 16:3 * t // 32] = w[:dim // 2, :t], kind[:dim // 8, :t // 32]
    w[:, 3 * t:], kind[:, 3 * t // 32:] = w[:, t:2 * t], kind[:, t // 32:t // 16]
    scale[2 * t:3 * t] = scale[:t]
    scale[3 * t:] = scale[t:2 * t] * 1.002
    scale[:] = half(scale)
    if not calm:  # columns that are longer than a number of half precision can be
        w[:, PATH], kind[:, 0] = 2 * (2 * ruled(rng.integers(-4096, 4096, (dim, 32))) + 1), 13
        scale[:32] = 1 / length(w[:, :32])
        scale[:] = half(scale)
    make = exact if ways & FOURS else matrix
    size, middle = (16, lambda n: np.zeros(n, 'f')) if ways & BOUNDED else (2, small)  # some units reach the limits
    m['experts'] = [(make(dim, 2 * hidden, size), make(hidden, dim, 1), middle(hidden)) for _ in range(layers * experts)]
    write_large(path, m, (expert(*e) for e in m['experts']), positions, text)
    return m


def int8(seed=0, dim=192, hidden=256, layers=3, vocab=1024, kv=1, theta=1e5):
    """A random INT8 model as `source` of the converter returns it."""
    rng = np.random.default_rng(seed)
    noise = lambda *s: rng.normal(size=s).astype('f')

    def matrix(k, n):
        w, size = rng.normal(size=(k, n)), 2.**rng.integers(-2, 6, (k // 4, n // 32))
        w = np.clip(np.round(w * np.repeat(np.repeat(size, 4, 0), 32, 1)), -128, 127).astype('i1')
        return w, np.float32(1 / np.sqrt((w.astype('d')**2).sum(0).mean()))

    t = vocab // 4
    table = np.clip(np.round(120 + 20 * rng.normal(size=(vocab, dim))), 0, 255).astype('u1')
    table[2 * t:3 * t, :dim // 2] = table[:t, :dim // 2]  # see ties()
    table[3 * t:] = table[t:2 * t]
    table[np.arange(3 * t, 4 * t), rng.integers(0, dim, t)] ^= 1
    shapes = [(dim, dim), (dim, kv * 64), (dim, kv * 64), (dim, dim), (dim, hidden), (dim, hidden), (hidden, dim)]
    parts = [dict({k: matrix(*s) for k, s in zip(NAMES, shapes)}, n1=np.exp(.2 * noise(dim)),
                  n2=np.exp(.2 * noise(dim))) for _ in range(layers)]
    return dict(layers=parts, norm=np.exp(.2 * noise(dim)), table=table, scale=np.float32(.01),
                zero=(100, 156)[seed % 2], theta=theta)


def exact(path, seed=0, positions=512, small=False, text=None, **shape):
    """Writes a random exact model and returns it."""
    m = int8(seed, **shape)
    cv.write_exact(path, m, positions, small=small, text=text)
    return m


def unit(x):
    return x / np.sqrt((x * x).mean() + 1e-5)


def softmax(z):
    p = np.exp(z - z.max())
    return p / p.sum()


def deep(path, seed=0, dim=128, hidden=64, vocab=1024, positions=1024, heads=8, query=64, rank=32, experts=32, top=3,
         choice=10, ratios=(0, 4, 128, 4), hashed=2, text=None, share=0, calm=False):
    """Writes a random model with the layers of DeepSeek V4 and returns it. ratios: tokens of an older vector in every layer.
    hashed: so many layers choose the experts by the token."""
    rng = np.random.default_rng(seed)
    noise = lambda *s: rng.normal(size=s).astype('f')
    length = lambda q: np.sqrt((q.astype('d')**2).sum(0) + 1)
    vector = lambda *s: np.exp(.2 * noise(*s)).astype('f2').astype('f')
    small = lambda *s: (.1 * noise(*s)).astype('f2').astype('f')
    wide, index = 512, 128

    def matrix(k, n, size):
        w, kind = grid(rng, k, n, wide=0 if calm else .02)
        return w, kind, half(size * np.exp(.3 * noise(n)) / length(w)), half(.1 * noise(n))

    def mixing(n):
        w = (noise(4 * dim, n) / (4 * dim)**.5).astype('f2').astype('f')
        return w, noise(n)

    def layer(i, ratio):
        two, A = ratio == 4, heads * wide
        both = 2 if two else 1
        columns = query + wide + (2 * both * wide if ratio else 0) + (heads + 4 * index if two else 0)
        m = [matrix(dim, (columns + 31) // 32 * 32, 2), matrix(query, A + (heads * index if two else 0), 2)]
        m += [matrix(A // 8, rank, 2) for _ in range(8)] + [matrix(8 * rank, dim, 1), matrix(dim, experts, 2)]
        v = dict(ha=mixing(24), hf=mixing(24), n1=vector(dim), z1=small(dim), n2=vector(dim), z2=small(dim),
                 qn=vector(query), zq=small(query), ao=vector(A), zo=small(A), kn=vector(wide), sink=noise(heads))
        half = [v['ha'][0], v['hf'][0]] + [v[k] for k in ('n1', 'z1', 'n2', 'z2', 'qn', 'zq', 'ao', 'zo', 'kn')]
        if ratio:
            v.update(cn=vector(wide), place=small(ratio, both * wide))
            half += [v['cn'], v['place']]
        if two:
            v.update(icn=vector(index), iplace=small(ratio, both * index))
            half += [v['icn'], v['iplace']]
        full = [v['ha'][1], v['hf'][1], v['sink']]
        if i < hashed:
            table = np.array([rng.choice(experts, top, False) for _ in range(vocab)], 'u1')
        else:
            table = None
            v['bias'] = .1 * noise(experts)
            full.append(v['bias'])
        return dict(v, m=m, half=half, full=full, hash=table, ratio=ratio)

    def table():
        w, kind = grid(rng, dim, vocab)
        return w, kind, half(np.exp(.3 * noise(vocab)) / length(w)), rng.permutation(vocab)

    m = dict(kv=1, heads=heads, head=wide, hidden=hidden, eps=1e-6, top=top, count=experts, share=share,
             often=np.c_[rng.random((len(ratios), experts))**4, np.ones(len(ratios))], speed=speeds(1e4, 64),
             norm=np.exp(.2 * noise(dim)), input=np.exp(.2 * noise(dim)) * 3, table=table(), first=table(),
             layers=[layer(i, r) for i, r in enumerate(ratios)],
             deep=dict(query=query, rank=rank, choice=choice, limit=1.5, scale=1.25, mixer=mixing(4),
                       speed=speeds(1.6e5, 64, (16, 256, 32, 1))))
    m['experts'] = [(matrix(dim, 2 * hidden, 2), matrix(hidden, dim, 1), np.concatenate([small(hidden), vector(hidden)]))
                    for _ in range(len(ratios) * (experts + 1))]
    write_large(path, m, (expert(*e) for e in m['experts']), positions, text)
    return m


class Reference:
    """A compact model in FP64 with the integer steps of the engine: UINT8 activations per row, bytes in the cache,
    14-bit queries."""

    def __init__(self, m, positions=512, theta=1e5):
        self.m = m
        self.dim = len(m['norm'])
        self.heads = self.dim // 64
        first = m['layers'][0]
        self.kv = len(first['cache']) if 'cache' in first else first['k_proj'][0].shape[1] // 64
        self.cos, self.sin = cv.rotary(positions, theta).astype('d')

    def product(self, x, w):
        """The inputs are rounded to 8 bits, the rest is exact."""
        q, weight_scale, bias = w
        low, high = min(0, x.min()), max(0, x.max())
        scale = np.float32(np.float32(high) - np.float32(low)) / np.float32(255)
        scale = scale if scale else np.float32(1)
        zero = np.clip(np.rint(-np.float32(low) / scale), 0, 255)
        code = np.clip(np.rint(x.astype('f') / scale) + zero, 0, 255)
        return bias + ((code - zero) @ q.astype('d')) * float(scale) * weight_scale

    def rope(self, x, t):
        """The pairs of a rotation are 16 apart in compact files: 16 fast cosine parts, 16 sine parts, then the slow
        ones."""
        out = x.copy()
        for part in range(2):
            a, b = x[32 * part:32 * part + 16], x[32 * part + 16:32 * part + 32]
            c, s = self.cos[t, 16 * part:16 * part + 16], self.sin[t, 16 * part:16 * part + 16]
            out[32 * part:32 * part + 16] = a * c - b * s
            out[32 * part + 16:32 * part + 32] = b * c + a * s
        return out

    @staticmethod
    def store(x, bits):
        """Keys or values as the cache returns them. Every row has one scale in half precision."""
        bits = np.repeat(bits, 4)
        most = (2.**(bits - 1) - 1) * 2.**(8 - bits)
        scale = float(np.float16(np.abs(x / most).max()))
        return np.clip(np.rint(x / scale * 2.**(bits - 8)), -128, 127) * 2.**(8 - bits) * scale

    def run(self, ids):
        """The hidden state after every token."""
        m, q_width = self.m, self.dim
        q, scale, order = m['table']
        place = np.empty(len(order), int)
        place[order] = np.arange(len(order))
        keys, values = [[] for _ in m['layers']], [[] for _ in m['layers']]
        out = []
        for t, token in enumerate(ids):
            x = q[:, place[token]] * m['input'].astype('d') * scale[place[token]]
            for w, K, V in zip(m['layers'], keys, values):
                a = self.product(unit(x) * w['n1'] - w['z1'], w['m'][0])
                queries, k, v = np.split(a, [q_width, q_width + 64 * self.kv])
                K.append([self.store(self.rope(k[64 * g:64 * g + 64], t), w['cache'][g, 0]) for g in range(self.kv)])
                V.append([self.store(v[64 * g:64 * g + 64], w['cache'][g, 1]) for g in range(self.kv)])
                y = np.empty(self.dim)
                for h in range(self.heads):
                    g = h * self.kv // self.heads
                    u = self.rope(queries[64 * h:64 * h + 64], t)
                    step = np.abs(u).max() / 8127
                    u = np.rint(u / step) * step
                    share = softmax(np.array([row[g] for row in K]) @ u * .125)
                    y[64 * h:64 * h + 64] = share @ np.array([row[g] for row in V])
                x = x + self.product(y * w['ao'] - w['zo'], w['m'][1])
                a = self.product(unit(x) * w['n2'] - w['z2'], w['m'][2]).reshape(-1, 2, 16)
                gate, up = a[:, 0].ravel(), a[:, 1].ravel()
                x = x + self.product(gate / (1 + np.exp(-gate)) * up - w['zd'], w['m'][3])
            out.append(unit(x) * m['norm'])
        return np.array(out)

    def scores(self, h):
        q, scale, order = self.m['table']
        out = np.empty(len(order))
        out[order] = (h @ q) * scale
        return out


class LargeReference(Reference):
    """The same for large models. gone: [layers, experts], those that cannot be asked."""
    gone = None

    def __init__(self, m, positions=512):
        self.m, self.dim, self.heads, self.kv = m, len(m['norm']), m['heads'], m['kv']
        angle = np.arange(positions)[:, None] * m['speed']
        self.cos, self.sin = np.cos(angle), np.sin(angle)

    def product(self, x, w):
        q, _, scale, bias = w
        return super().product(x, (q, scale, bias))

    def rope(self, x, t):
        out = x.copy()
        for i in range(0, len(x), 32):  # 16 pairs
            a, b, c, s = x[i:i + 16], x[i + 16:i + 32], self.cos[t, i // 2:i // 2 + 16], self.sin[t, i // 2:i // 2 + 16]
            out[i:i + 16], out[i + 16:i + 32] = a * c - b * s, b * c + a * s
        return out

    def unit(self, x):
        return x / np.sqrt((x * x).mean() + self.m['eps'])

    def gated(self, y, mean):
        y = y.reshape(-1, 2, 16)
        gate, up = y[:, 0].ravel(), y[:, 1].ravel()
        if self.m.get('ways', 0) & BOUNDED:
            gate, up = np.minimum(gate, BOUND), np.clip(up, -BOUND, BOUND) + 1
            return gate / (1 + np.exp(-STEEP * gate)) * up - mean
        return gate / (1 + np.exp(-gate)) * up - mean

    def run(self, ids):
        m, hd = self.m, self.m['head']
        if m['ways'] & RAW:
            unit = lambda x, w, g: x
        else:
            unit = lambda x, w, g: self.unit(x) * w[g]
        w, _, scale, order = m['first'] or m['table']
        place = np.empty(len(order), int)
        place[order] = np.arange(len(order))
        keys, values = [[] for _ in m['layers']], [[] for _ in m['layers']]
        out, self.routes = [], []
        for t, token in enumerate(ids):
            x = w[:, place[token]] * m['input'].astype('d') * scale[place[token]]
            for l, (f, K, V) in enumerate(zip(m['layers'], keys, values)):
                a = self.product(self.unit(x) * f['n1'] - f['z1'], f['m'][0]).reshape(-1, hd)
                bits = f['cache'].reshape(self.kv, 2, -1)
                K.append([self.store(self.rope(unit(a[self.heads + g], f.get('nk'), g), t), bits[g, 0])
                          for g in range(self.kv)])
                V.append([self.store(a[self.heads + self.kv + g], bits[g, 1]) for g in range(self.kv)])
                y = np.empty((self.heads, hd))
                first = max(0, t + 1 - m['window']) if m['window'] and l % 2 == 0 else 0
                for h in range(self.heads):
                    g = h * self.kv // self.heads
                    u = self.rope(unit(a[h], f.get('nq'), g), t)
                    step = np.abs(u).max() / 8127
                    u = np.rint(u / step) * step
                    score = np.array([row[g] for row in K[first:]]) @ u / hd**.5
                    share = softmax(np.append(score, f['sink'][h]))[:-1] if 'sink' in f else softmax(score)
                    y[h] = share @ np.array([row[g] for row in V[first:]])
                x = x + self.product(y.ravel() * f['ao'] - f['zo'], f['m'][1])
                a = self.unit(x) * f['n2'] - f['z2']
                if not m['top']:
                    x = x + self.product(self.gated(self.product(a, f['m'][2]), f['zd']), f['m'][3])
                    continue
                score = self.product(a, f['m'][2])
                if self.gone is not None:
                    score = np.where(self.gone[l], -np.inf, score)
                best = np.sort(np.lexsort((np.arange(len(score)), -score))[:m['top']])
                share = softmax(score[best])
                best, share = best[share >= m['share']], share[share >= m['share']]
                self.routes.append(best)
                for e, s in zip(best, share):
                    gate, down, mean = m['experts'][l * len(score) + e]
                    x = x + s * self.product(self.gated(self.product(a, gate), mean), down)
            out.append(self.unit(x) * m['norm'])
        return np.array(out)

    def scores(self, h):
        w, _, scale, order = self.m['table']
        out = np.empty(len(order))
        out[order] = (h @ w) * scale
        return out


class DeepReference(LargeReference):
    """The same for DeepSeek V4. It looks at whole texts, the engine goes token by token."""
    gone = None

    def __init__(self, m, positions=1024):
        self.m, self.dim, self.heads = m, len(m['norm']), m['heads']
        angle = [np.arange(positions)[:, None] * s for s in (m['speed'], m['deep']['speed'])]
        self.turns = [(np.cos(a), np.sin(a)) for a in angle]

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def turn(self, x, t, older, back=False):
        """Rotates the last 64 numbers for position t."""
        cos, sin = (a[t] for a in self.turns[older])
        out, sin = x.copy(), -sin if back else sin
        for i in range(2):
            u, v = x[..., i * 32 - 64:i * 32 - 48], x[..., i * 32 - 48:x.shape[-1] + i * 32 - 32]
            c, s, at = cos[16 * i:16 * i + 16], sin[16 * i:16 * i + 16], x.shape[-1] - 64 + 32 * i
            out[..., at:at + 16], out[..., at + 16:at + 32] = u * c - v * s, v * c + u * s
        return out

    @staticmethod
    def bytes(x):
        unit = np.abs(x).max() / 127 + 1e-30
        return np.rint(x / unit) * unit

    def weights(self, H, w):
        return self.unit(H.ravel()) @ w[0].astype('d') + w[1]

    def mix(self, H, w):
        """Input of a block, weights of its result, mixed branches."""
        g, little = self.weights(H, w), 1e-6
        c = np.array([softmax(r) for r in g[8:].reshape(4, 4)]) + little
        c = c / (c.sum(0) + little)
        for _ in range(19):
            c = c / (c.sum(1, keepdims=True) + little)
            c = c / (c.sum(0) + little)
        return (self.sigmoid(g[:4]) + little) @ H, 2 * self.sigmoid(g[4:8]), c.T @ H

    def older(self, v, gate, place, norm, ratio, turned):
        """Vectors for groups of tokens. v, gate [tokens, d or 2 d]. With 2 d the first half counts for the next group."""
        d, out = len(norm), []
        for g in range(len(v) // ratio):
            now = slice(g * ratio, g * ratio + ratio)
            x, w = v[now, -d:], gate[now, -d:] + place[:, -d:]
            if v.shape[1] > d and g:
                then = slice(now.start - ratio, now.start)
                x, w = np.r_[v[then, :d], x], np.r_[gate[then, :d] + place[:, :d], w]
            w = np.exp(w - w.max(0))
            out.append(self.bytes(self.turn(self.unit((x * w).sum(0) / w.sum(0)) * norm, g * ratio, True)))
        return np.array(out).reshape(-1, d)

    def attention(self, a, f):
        """a: results of the first matrix for all tokens. Returns what the attention gives back."""
        m, d, ratio = self.m, self.m['deep'], f['ratio']
        Q, old = d['query'], ratio > 0
        both, at = 2 if ratio == 4 else 1, Q + 512
        now = np.array([self.bytes(self.turn(self.unit(x[Q:at]) * f['kn'], t, old)) for t, x in enumerate(a)])
        take = lambda n: a[:, at:at + n]
        if ratio:
            v, gate = take(both * 512), a[:, at + both * 512:at + 2 * both * 512]
            then = self.older(v, gate, f['place'], f['cn'], ratio, old)
        if ratio == 4:
            at += 4 * 512
            head = take(self.heads)
            at += self.heads
            index = self.older(take(256), a[:, at + 256:at + 512], f['iplace'], f['icn'], 4, old)
        out = np.empty((len(a), self.heads * 512))
        for t, x in enumerate(a):
            q = self.product(self.unit(x[:Q]) * f['qn'] - f['zq'], f['m'][1])
            see = now[max(0, t - 127):t + 1]
            if ratio:
                n = (t + 1) // ratio
                best = np.arange(n)
                if ratio == 4 and n > d['choice']:
                    u = q[self.heads * 512:].reshape(self.heads, 128)
                    u = np.array([self.bytes(self.turn(y, t, True)) for y in u])
                    score = (np.maximum(u @ index[:n].T, 0) * head[t][:, None]).sum(0)
                    best = np.sort(np.lexsort((best, -score))[:d['choice']])
                    self.best.append(best)
                see = np.r_[see, then[best]]
            for h in range(self.heads):
                u = self.bytes(self.turn(self.unit(q[512 * h:512 * h + 512]), t, old))
                p = softmax(np.append(see @ u / 512**.5, f['sink'][h]))
                out[t, 512 * h:512 * h + 512] = self.turn(p[:-1] @ see, t, old, True)
        return out

    def gated(self, y, factors):
        limit = self.m['deep']['limit']
        mean, size = factors.astype('d').reshape(2, -1)
        y = y.reshape(-1, 2, 16)
        gate, up = np.minimum(y[:, 0].ravel(), limit), np.clip(y[:, 1].ravel(), -limit, limit)
        return gate * self.sigmoid(gate) * up * size - mean

    def run(self, ids):
        m, d, E = self.m, self.m['deep'], self.m['count']
        w, _, scale, order = m['first']
        place = np.empty(len(order), int)
        place[order] = np.arange(len(order))
        x = [w[:, place[i]] * m['input'].astype('d') * scale[place[i]] for i in ids]
        H, self.routes, self.best = np.repeat(np.array(x)[:, None], 4, 1), [], []
        for l, f in enumerate(m['layers']):
            x, after, H = (np.array(y) for y in zip(*[self.mix(h, f['ha']) for h in H]))
            a = np.array([self.product(self.unit(y) * f['n1'] - f['z1'], f['m'][0]) for y in x])
            o = self.attention(a, f) * f['ao'] - f['zo']
            for t, y in enumerate(o):
                y = np.concatenate([self.product(v, k) for v, k in zip(y.reshape(8, -1), f['m'][2:10])])
                H[t] += after[t][:, None] * self.product(y, f['m'][10])
            x, after, H = (np.array(y) for y in zip(*[self.mix(h, f['hf']) for h in H]))
            for t, y in enumerate(x):
                z = self.unit(y) * f['n2'] - f['z2']
                s = np.sqrt(np.log1p(np.exp(self.product(z, f['m'][11]))))
                gone = np.zeros(E, bool) if self.gone is None else self.gone[l]
                if f['hash'] is not None:
                    best = np.sort(f['hash'][ids[t]]).astype(int)
                    best = best[~gone[best]]
                else:
                    best = np.sort(np.lexsort((np.arange(E), -np.where(gone, -np.inf, s + f['bias'])))[:m['top']])
                share = s[best] / s[best].sum()
                best, share = best[share >= m['share']], share[share >= m['share']] * d['scale']
                self.routes.append(best)
                y = np.zeros(self.dim)
                for e, p in zip(np.append(best, E), np.append(share, 1)):
                    gate, down, factors = m['experts'][l * (E + 1) + e]
                    y += p * self.product(self.gated(self.product(z, gate), factors), down)
                H[t] += after[t][:, None] * y
        w = [self.sigmoid(self.weights(h, d['mixer'])) + 1e-6 for h in H]
        return np.array([self.unit(p @ h) * m['norm'] for p, h in zip(w, H)])


class ExactReference(Reference):
    """The same for exact files: INT8 weights with one scale per matrix, keys and values that are not rounded."""

    def rope(self, x, t):
        a, b = x[:32], x[32:]
        return np.concatenate([a * self.cos[t] - b * self.sin[t], b * self.cos[t] + a * self.sin[t]])

    def run(self, ids):
        """Also keeps the keys and values: cache [keys, values] of [layers, heads, positions, 64]."""
        m, out = self.m, []
        keys, values = [[] for _ in m['layers']], [[] for _ in m['layers']]
        for t, token in enumerate(ids):
            x = (m['table'][token].astype('d') - m['zero']) * float(m['scale'])
            for w, K, V in zip(m['layers'], keys, values):
                by = lambda x, name: self.product(x, (w[name][0], float(w[name][1]), 0.))
                a = unit(x) * w['n1']
                q, k, v = (by(a, name).reshape(-1, 64) for name in ('q_proj', 'k_proj', 'v_proj'))
                K.append([self.rope(u, t) for u in k])
                V.append(v)
                y = np.empty((self.heads, 64))
                for h in range(self.heads):
                    g = h * self.kv // self.heads
                    share = softmax(np.array([row[g] for row in K]) @ self.rope(q[h], t) * .125)
                    y[h] = share @ np.array([row[g] for row in V])
                x = x + by(y.ravel(), 'o_proj')
                a = unit(x) * w['n2']
                gate, up = by(a, 'gate_proj'), by(a, 'up_proj')
                x = x + by(gate / (1 + np.exp(-gate)) * up, 'down_proj')
            out.append(unit(x) * m['norm'])
        self.cache = [np.array(c).transpose(0, 2, 1, 3) for c in (keys, values)]
        return np.array(out)

    def scores(self, h):
        return ((self.m['table'].astype('d') - self.m['zero']) @ h) * float(self.m['scale'])
