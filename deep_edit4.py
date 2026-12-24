"""Random models of kind 3 for the tests. Run once in the worktree deep."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('tests/synthetic.py',
    ('''class Reference:
    """A compact model in FP64''', '''def deep(path, seed=0, dim=128, hidden=64, vocab=1024, positions=1024, heads=8, query=64, rank=32, experts=32, top=3,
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
    """A compact model in FP64'''),
    ('''class ExactReference(Reference):''', '''class DeepReference(LargeReference):
    """The same for DeepSeek V4. It looks at whole texts, the engine goes token by token."""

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
                if f['hash'] is not None:
                    best = np.sort(f['hash'][ids[t]]).astype(int)
                else:
                    best = np.sort(np.lexsort((np.arange(E), -(s + f['bias'])))[:m['top']])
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


class ExactReference(Reference):'''),
)
