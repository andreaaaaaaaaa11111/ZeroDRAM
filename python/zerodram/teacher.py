"""Floating point model for the compressor: loading, forward pass and gradients in NumPy. Weights are [inputs,
outputs]."""
import struct

import numpy as np

# Numbers in GGUF metadata.
KINDS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
BLOCK = np.dtype([('scale', '<f2'), ('codes', 'i1', 32)])  # of Q8_0


def header(f):
    """Metadata of a GGUF file and its tensors: name, shape, type, offset."""
    def number(kind):
        return struct.unpack('<' + kind, f.read(struct.calcsize('<' + kind)))[0]

    def text():
        return f.read(number('Q')).decode('utf8', 'replace')

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            kind, n = number('I'), number('Q')
            return [value(kind) for _ in range(n)]
        return number(KINDS[kind])

    if f.read(4) != b'GGUF':
        raise ValueError('not a GGUF file')
    number('I')  # version
    tensors, keys = number('Q'), number('Q')
    meta = {}
    for _ in range(keys):
        key = text()
        meta[key] = value(number('I'))
    info = []
    for _ in range(tensors):
        name = text()
        shape = [number('Q') for _ in range(number('I'))]
        info.append((name, shape, number('I'), number('Q')))
    return meta, info


def metadata(path):
    with open(path, 'rb') as f:
        return header(f)[0]


def read_tensors(f, info, start):
    out = {}
    for name, shape, kind, at in info:
        f.seek(start + at)
        n = int(np.prod(shape))
        if kind == 0:
            x = np.frombuffer(f.read(4 * n), '<f4')
        elif kind == 1:
            x = np.frombuffer(f.read(2 * n), '<f2').astype('f')
        elif kind == 8:
            b = np.frombuffer(f.read(n // 32 * BLOCK.itemsize), BLOCK)
            x = (b['codes'].astype('f') * b['scale'].astype('f')[:, None]).ravel()
        else:
            raise ValueError(f'{name}: only F32, F16 and Q8_0 tensors are supported')
        out[name] = x.reshape(shape[::-1])
    return out


def load_gguf(path):
    """Llama-type GGUF files with F32, F16 or Q8_0 tensors and tied embeddings."""
    with open(path, 'rb') as f:
        meta, info = header(f)
        a = meta.get('general.alignment', 32)
        w = read_tensors(f, info, (f.tell() + a - 1) // a * a)
    if 'output.weight' in w:
        raise ValueError('only models with tied embeddings are supported')
    heads, kv = meta['llama.attention.head_count'], meta['llama.attention.head_count_kv']

    def rotary(x, heads):
        """GGUF rotates neighbours, this engine the pairs (d, d+32)."""
        n = len(x)
        return x.reshape(heads, n // heads // 2, 2, -1).swapaxes(1, 2).reshape(n, -1)

    layers = []
    for i in range(meta['llama.block_count']):
        get = lambda key: w[f'blk.{i}.{key}.weight']
        layers.append(dict(
            a=np.concatenate([rotary(get('attn_q'), heads).T, rotary(get('attn_k'), kv).T, get('attn_v').T], 1),
            o=get('attn_output').T.copy(), m=np.concatenate([get('ffn_gate').T, get('ffn_up').T], 1),
            d=get('ffn_down').T.copy(), n1=get('attn_norm'), n2=get('ffn_norm')))
    return dict(layers=layers, norm=w['output_norm.weight'], table=w['token_embd.weight'].copy(), heads=heads, kv=kv,
                theta=float(meta.get('llama.rope.freq_base', 1e4)))


def load_onnx(path):
    """The INT8 export that `convert` reads, as floating point numbers."""
    from .convert import NAMES, source
    m = source(path)
    q, k, v, o, gate, up, down = NAMES
    layers = []
    for x in m['layers']:
        join = lambda *names: np.concatenate([x[name][0].astype('f') * x[name][1] for name in names], 1)
        layers.append(dict(a=join(q, k, v), o=join(o), m=join(gate, up), d=join(down), n1=x['n1'], n2=x['n2']))
    return dict(layers=layers, norm=m['norm'], table=(m['table'].astype('f') - m['zero']) * m['scale'],
                heads=m['table'].shape[1] // 64, kv=m['layers'][0][k][0].shape[1] // 64,
                theta=m['theta'])


def load(path):
    return (load_onnx if str(path).endswith('.onnx') else load_gguf)(path)


def rms(x):
    return np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


def gated(a):
    """silu(gate)*up, its derivatives with respect to gate and up."""
    n = a.shape[-1] // 2
    gate, up = a[..., :n], a[..., n:]
    s = 1 / (1 + np.exp(-np.clip(gate, -60, 60)))
    t = gate * s
    return t * up, s * (1 + gate * (1 - s)) * up, t


def logprob(h, table):
    z = h @ table.T
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class Net:
    """x: residual stream [batch*time, dim]. A layer has four products: a (Q, K, V), o, m (gate, up) and d."""

    def __init__(self, m, time):
        self.m, self.H, self.G, self.T = m, m['heads'], m['kv'], time
        turn = np.arange(time)[:, None] * (1 / m['theta']**(np.arange(0, 64, 2) / 64))
        self.cos, self.sin = np.cos(turn).astype('f'), np.sin(turn).astype('f')
        self.mask = np.triu(np.full((time, time), -1e30, 'f'), 1)
        self.cut = [self.H * 64, (self.H + self.G) * 64]
        self.shared = self.H // self.G  # query heads for one key/value head

    def heads(self, x, count):
        return x.reshape(-1, self.T, count, 64).swapaxes(1, 2)

    def flat(self, x):
        return x.swapaxes(1, 2).reshape(x.shape[0] * self.T, -1)

    def turn(self, x, back=False):
        """Rotates queries or keys by their position."""
        u, v, c, s = x[..., :32], x[..., 32:], self.cos, -self.sin if back else self.sin
        return np.concatenate([u * c - v * s, v * c + u * s], -1)

    def split(self, a):
        q, k, v = np.split(a, self.cut, 1)
        return self.turn(self.heads(q, self.H)), self.turn(self.heads(k, self.G)), self.heads(v, self.G)

    def attend(self, q, k, v):
        a = np.matmul(q, np.repeat(k, self.shared, 1).swapaxes(-1, -2)) * .125
        a += self.mask
        a -= a.max(-1, keepdims=True)
        np.exp(a, out=a)
        a /= a.sum(-1, keepdims=True)
        return self.flat(np.matmul(a, np.repeat(v, self.shared, 1))), a

    def attend_back(self, g, q, k, v, a):
        """Gradients of the rotated queries and keys and of the values."""
        g = self.heads(g, self.H)
        gather = lambda x: x.reshape(len(q), self.G, self.shared, self.T, 64).sum(2)
        gv = gather(np.matmul(a.swapaxes(-1, -2), g))
        s = np.matmul(g, np.repeat(v, self.shared, 1).swapaxes(-1, -2))
        s = a * (s - (s * a).sum(-1, keepdims=True)) * .125
        return np.matmul(s, np.repeat(k, self.shared, 1)), gather(np.matmul(s.swapaxes(-1, -2), q)), gv

    def layer(self, i, x, keep=False):
        """One layer. keep: also what `back` needs, with the inputs of the four products under their names."""
        w = self.m['layers'][i]
        r1 = rms(x)
        a = x / r1 * w['n1']
        q, k, v = self.split(a @ w['a'])
        o, share = self.attend(q, k, v)
        y = x + o @ w['o']
        r2 = rms(y)
        n = y / r2 * w['n2']
        d, d_gate, d_up = gated(n @ w['m'])
        z = y + d @ w['d']
        if not keep:
            return z
        return z, dict(x=x, r1=r1, a=a, q=q, k=k, v=v, share=share, o=o, y=y, r2=r2, m=n, d_gate=d_gate, d_up=d_up, d=d)

    @staticmethod
    def norm_back(g, x, r, n):
        t = g * n / r
        return t - x / (r * r) * (t * x).mean(-1, keepdims=True)

    def back(self, i, g, c, out):
        """g: gradient of the layer output. out(product, gradient) and out('cache', (keys, values)) receive the inner
        ones."""
        w = self.m['layers'][i]
        out('d', g)
        t = g @ w['d'].T
        t = np.concatenate([t * c['d_gate'], t * c['d_up']], 1)
        out('m', t)
        g = g + self.norm_back(t @ w['m'].T, c['y'], c['r2'], w['n2'])
        out('o', g)
        gq, gk, gv = self.attend_back(g @ w['o'].T, c['q'], c['k'], c['v'], c['share'])
        out('cache', (gk, gv))
        t = np.concatenate([self.flat(self.turn(gq, True)), self.flat(self.turn(gk, True)), self.flat(gv)], 1)
        out('a', t)
        return g + self.norm_back(t @ w['a'].T, c['x'], c['r1'], w['n1'])

    def hidden(self, ids):
        x = self.m['table'][ids.ravel()]
        for i in range(len(self.m['layers'])):
            x = self.layer(i, x)
        return x / rms(x) * self.m['norm']
