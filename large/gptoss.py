"""Makes the file of gpt-oss-20b or gpt-oss-120b from the weights that OpenAI has published. It needs no GPU, only numpy.

The experts are nine tenths of all weights. They have 4 bits in the original already, and stay exactly as they are. The
rest, with 16 bits in the original, is rounded to whole numbers with a small error: see --fine.

    python gptoss.py make FOLDER OUT.zdram     the file
    python gptoss.py check FOLDER OUT.zdram TEXT.npz     its answers and those of the original for some texts"""
import argparse
import json
import mmap
import struct
import sys
import time
from pathlib import Path

import numpy as np

from zerodram.core import library
from zerodram.large import BOUNDED, FOURS, RAW, SINKS, expert, speeds, write_large

CODES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], 'f')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Weights:
    """The safetensors files of a folder. Numbers with 16 bits come out as FP32."""

    def __init__(self, folder):
        self.at, self.folder = {}, Path(folder)
        self.config = json.loads((self.folder / 'config.json').read_text())
        for path in sorted(self.folder.glob('*.safetensors')):
            with open(path, 'rb') as f:
                b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            size, = struct.unpack('<Q', b[:8])
            for name, x in json.loads(b[8:8 + size]).items():
                if name != '__metadata__':
                    self.at[name] = b, 8 + size + x['data_offsets'][0], x['dtype'], x['shape']

    def raw(self, name, rows=slice(None)):
        b, at, kind, shape = self.at[name]
        kind = {'BF16': '<u2', 'U8': 'u1', 'F32': '<f4'}[kind]
        return np.frombuffer(b, kind, int(np.prod(shape)), at).reshape(shape)[rows]

    def __call__(self, name, rows=slice(None)):
        x = self.raw(name, rows)
        return (x.astype('<u4') << 16).view('<f4') if x.dtype == '<u2' else x


def codes(blocks, scales):
    """A matrix of an expert: codes [columns, inputs], the power of two of every 32 inputs of a column, 0 for the smallest one,
    and what the numbers 0 1 2 3 4 6 8 12 have to be multiplied with [columns]."""
    code = np.stack([blocks & 15, blocks >> 4], -1).reshape(len(blocks), -1)
    used = (code.reshape(*scales.shape, 32) & 7).any(-1)
    power = np.where(used, scales.astype('i4'), 255)
    least = power.min(1)
    least[least == 255] = 127
    return code, np.where(used, power - least[:, None], 0), 2.**(least - 128)


def columns(n):
    """The place of the columns in the original: 16 gates, 16 of what they multiply, and so on."""
    x = np.arange(n).reshape(-1, 16)
    return np.stack([2 * x, 2 * x + 1], 1).ravel()


def one(w, layer, e):
    """The bytes of an expert."""
    p, parts = f'model.layers.{layer}.mlp.experts.', []
    for name in 'gate_up_proj', 'down_proj':
        code, power, scale = codes(w.raw(p + name + '_blocks', e), w.raw(p + name + '_scales', e))
        bias, order = w(p + name + '_bias', e), columns(len(code) // 2) if name[0] == 'g' else np.arange(len(code))
        parts.append((None, (code[order], power[order]), scale[order], bias[order]))
    return expert(*parts, np.zeros(len(parts[0][2]) // 2))


def grid(w, step, threads=4):
    """Rounds a matrix [inputs, columns]. step [columns]: one of the numbers t*(2y+1). The numbers y follow the rule that saves a
    bit (src/round.cpp). Returns the numbers, the kinds of their blocks and the step. That is larger where 12 bits would not be enough
    for the largest weight of a column."""
    k, n = w.shape
    step = np.maximum(step, np.abs(w).max(0) / 8180.)
    out, kind = np.empty((k, n), '<i2'), np.empty((k // 4, n // 32), 'u1')
    unit, ones = np.eye(64, dtype='f'), np.ones(max(64, n), 'f')
    for a in range(0, k, 64):
        x = np.ascontiguousarray(w[a:a + 64] / (4 * step) - .5, 'f')
        m, y = len(x), np.empty(x.shape, '<i2')
        u = unit if m == 64 else np.eye(m, dtype='f')
        library().zd_round(x.ctypes.data, m, n, u.ctypes.data, ones.ctypes.data, ones.ctypes.data, threads, y.ctypes.data)
        most = np.maximum(y, -1 - y).reshape(m // 4, 4, n // 32, 32).max((1, 3))
        kind[a // 4:(a + m) // 4] = np.maximum(2, np.ceil(np.log2(most + 1.)).astype('i4') + 1)
        out[a:a + m] = 4 * y + 2
    assert kind.max() <= 12, 'numbers out of range'
    return out, kind, step


ERROR = 2.044  # of the numbers of `grid` in units of the step


def even(w, fine, least=0.):
    """Rounds every column with the same relative error, or a larger one if the column is smaller than `least` times the mean."""
    size = np.sqrt((w.astype('d')**2).mean(0))
    return grid(w, np.maximum(size, least * np.sqrt((size**2).mean())) * fine / ERROR)


def table(w, name, fine, least):
    """A token table [dimensions, tokens], the shortest rows first."""
    x = w.raw(name)
    size = np.concatenate([(w(name, slice(a, a + 8192))**2).sum(1) for a in range(0, len(x), 8192)])
    order = size.argsort(kind='stable')
    n, k = x.shape
    parts, scale = [], np.empty(n)
    mean = np.sqrt(size.mean() / k)
    for a in range(0, n, 8192):
        s = slice(a, a + 8192)
        *part, scale[s] = grid(w(name, order[s]).T, np.maximum(np.sqrt(size[order[s]] / k), least * mean) * fine / ERROR)
        parts.append(part)
    return *(np.concatenate(x, 1) for x in zip(*parts)), scale, order


def model(w, o):
    """What `write_large` needs, without the experts."""
    c = w.config
    heads, kv, hd, layers = (c[k] for k in ('num_attention_heads', 'num_key_value_heads', 'head_dim', 'num_hidden_layers'))
    r, kinds = c['rope_scaling'], [t == 'sliding_attention' for t in c['layer_types']]
    assert r['rope_type'] == 'yarn' and r['truncate'] is False and kinds == [i % 2 == 0 for i in range(layers)]
    assert c['swiglu_limit'] == 7 and c['hidden_act'] == 'silu' and not c['tie_word_embeddings']
    stretch = r['factor'], r['original_max_position_embeddings'], r['beta_fast'], r['beta_slow']
    more = (.1 * np.log(r['factor']) + 1)**2  # queries and keys grow by the root of it
    x = np.arange(hd // 2).reshape(-1, 16)
    turned, D = np.stack([x, x + hd // 2], 1).ravel(), c['hidden_size']  # 16 cosine parts, 16 sine parts
    parts = []
    for i in range(layers):
        t, m = lambda s: w(f'model.layers.{i}.{s}'), []
        for names in ('q', 'k', 'v'), ('o',):
            W = [t(f'self_attn.{n}_proj.weight') for n in names]
            b = [t(f'self_attn.{n}_proj.bias').astype('d') for n in names]
            for j, n in enumerate(names):
                if n in 'qk':
                    order = (np.arange(len(b[j]) // hd)[:, None] * hd + turned).ravel()
                    W[j], b[j] = W[j][order], b[j][order]
                if n == 'q':
                    W[j], b[j] = W[j] * np.float32(more), b[j] * more
            m.append((*even(np.concatenate(W).T, o.fine), np.concatenate(b)))
        m.append((*even(t('mlp.router.weight').T, o.fine / 4), t('mlp.router.bias').astype('d')))
        parts.append(dict(m=m, n1=t('input_layernorm.weight'), z1=np.zeros(D), n2=t('post_attention_layernorm.weight'),
                          z2=np.zeros(D), ao=np.ones(heads * hd), zo=np.zeros(heads * hd), sink=t('self_attn.sinks'),
                          cache=np.full((kv, 2 * hd // 64, 16), o.cache)))
        log(f'layer {i}:', *(f'{(k.astype("d") - 1).mean():.2f}' for _, k, *_ in m), 'bits')
    return dict(kv=kv, heads=heads, head=hd, hidden=c['intermediate_size'], theta=c['rope_theta'], eps=c['rms_norm_eps'],
                speed=speeds(c['rope_theta'], hd, stretch, False), ways=RAW | BOUNDED | FOURS | SINKS, window=c['sliding_window'],
                top=c['num_experts_per_tok'], count=c['num_local_experts'], share=0, norm=w('model.norm.weight'), input=np.ones(D),
                table=table(w, 'lm_head.weight', o.last, .5), first=table(w, 'model.embed_tokens.weight', o.first, .01), layers=parts)


class Original:
    """The model as it was published, in FP32. It reads one layer after the other."""

    def __init__(self, w):
        self.w, self.c = w, w.config

    def matrix(self, layer, e, name):
        p = f'model.layers.{layer}.mlp.experts.{name}_proj_'
        code, scales = self.w.raw(p + 'blocks', e), self.w.raw(p + 'scales', e)
        x = CODES[np.stack([code & 15, code >> 4], -1).reshape(*scales.shape, 32)]
        return np.ldexp(x, scales.astype('i4')[:, :, None] - 127).reshape(len(code), -1), self.w(p + 'bias', e)

    def unit(self, x):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.c['rms_norm_eps'])

    def attention(self, i, x):
        c, t = self.c, lambda n: self.w(f'model.layers.{i}.self_attn.{n}')
        T, hd, H, G = len(x), c['head_dim'], c['num_attention_heads'], c['num_key_value_heads']
        q, k, v = (x @ t(n + '_proj.weight').T + t(n + '_proj.bias') for n in 'qkv')
        r = c['rope_scaling']
        speed = speeds(c['rope_theta'], hd, (r['factor'], r['original_max_position_embeddings'], r['beta_fast'], r['beta_slow']), False)
        turn, more = np.arange(T)[:, None, None] * speed, .1 * np.log(r['factor']) + 1
        cos, sin = (np.cos(turn) * more).astype('f'), (np.sin(turn) * more).astype('f')

        def rope(y, n):
            a, b = np.split(y.reshape(T, n, hd), 2, -1)
            return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)
        q, k, v, sinks = rope(q, H), rope(k, G), v.reshape(T, G, hd), t('sinks')
        place = np.arange(T)[:, None] - np.arange(T)
        hidden = (place < 0) | (place >= c['sliding_window'] if c['layer_types'][i] == 'sliding_attention' else False)
        y = np.empty((T, H, hd), 'f')
        for h in range(H):
            g = h * G // H
            s = np.where(hidden, -np.inf, q[:, h] @ k[:, g].T / hd**.5)
            s = np.concatenate([s, np.full((T, 1), sinks[h])], 1)
            s = np.exp(s - s.max(1, keepdims=True))
            y[:, h] = (s / s.sum(1, keepdims=True))[:, :-1] @ v[:, g]
        return y.reshape(T, -1) @ t('o_proj.weight').T + t('o_proj.bias')

    def experts(self, i, x):
        """The chosen experts of every row, and the result."""
        s = x @ self.w(f'model.layers.{i}.mlp.router.weight').T + self.w(f'model.layers.{i}.mlp.router.bias')
        best = np.argsort(-s, 1, 'stable')[:, :self.c['num_experts_per_tok']]
        share = np.take_along_axis(s, best, 1)
        share = np.exp(share - share.max(1, keepdims=True))
        share, out = share / share.sum(1, keepdims=True), np.zeros_like(x)
        for e in np.unique(best):
            row, slot = np.nonzero(best == e)
            (a, b), (d, f) = self.matrix(i, e, 'gate_up'), self.matrix(i, e, 'down')
            y = x[row] @ a.T + b
            g, u = np.minimum(y[:, ::2], 7), np.clip(y[:, 1::2], -7, 7)
            out[row] += ((g / (1 + np.exp(-1.702 * g)) * (u + 1)) @ d.T + f) * share[row, slot, None]
        return best, out

    def run(self, texts):
        """The last states of some texts [rows, dimensions] before the scores."""
        x = [self.w('model.embed_tokens.weight', t) for t in texts]
        self.routes = []
        for i in range(self.c['num_hidden_layers']):
            n1, n2 = (self.w(f'model.layers.{i}.{n}_layernorm.weight') for n in ('input', 'post_attention'))
            x = [y + self.attention(i, self.unit(y) * n1) for y in x]
            z = np.concatenate(x)
            best, more = self.experts(i, self.unit(z) * n2)
            self.routes.append(best)
            x = np.split(z + more, np.cumsum([len(t) for t in texts])[:-1])
        return [self.unit(y) * self.w('model.norm.weight') for y in x]

    def scores(self, h):
        x = self.w.raw('lm_head.weight')
        return np.concatenate([h @ self.w('lm_head.weight', slice(a, a + 8192)).T for a in range(0, len(x), 8192)], 1)


def compare(p, q):
    """How far the shares of all tokens for scores q are from those for p, and how often the best one is the same."""
    p, q = (x.astype('d') - x.max(1, keepdims=True) for x in (p, q))
    p, q = (x - np.log(np.exp(x).sum(1, keepdims=True)) for x in (p, q))
    return (np.exp(p) * (p - q)).sum(1), p.argmax(1) == q.argmax(1)


def check(w, path, texts, names):
    """Texts are rows of tokens."""
    import zerodram as zd
    start, o = time.time(), Original(w)
    want = o.run(texts)
    log(f'the original: {time.time() - start:.0f} s')
    with zd.Model(str(path)) as m:
        for name, t, h in zip(names, texts, want):
            with m.session(len(t)) as s:
                got = np.concatenate([zd.run([(s, t[a:a + 128])])[0] for a in range(0, len(t), 128)])
            kl, same = zip(*(compare(o.scores(h[a:a + 32]), m.scores(got[a:a + 32])) for a in range(0, len(t), 32)))
            log(f'{name}: {len(t)} tokens, KL {np.concatenate(kl).mean():.5f}, same first word {np.concatenate(same).mean():.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=('make', 'check'))
    p.add_argument('folder')
    p.add_argument('file')
    p.add_argument('texts', nargs='?')
    p.add_argument('--fine', type=float, default=.02, help='relative error of the matrices of the attention')
    p.add_argument('--last', type=float, default=.03, help='the same for the last table')
    p.add_argument('--first', type=float, default=.03, help='and for the first one')
    p.add_argument('--cache', type=int, default=8, help='bits of the numbers that the engine keeps for every token')
    p.add_argument('--positions', type=int, default=131072)
    o = p.parse_args()
    w = Weights(o.folder)
    if o.task == 'check':
        with np.load(o.texts) as t:
            return check(w, o.file, [t[k] for k in t], list(t))
    m, text, tokens = model(w, o), None, w.folder / 'tokenizer.json'
    if tokens.exists():
        from zerodram.text import from_openai
        text = from_openai(tokens)
    name = f'gpt-oss-{"20b" if len(m["layers"]) == 24 else "120b"}'
    note = dict(name=name, license='Apache-2.0', origin=f'https://huggingface.co/openai/{name}')
    experts = (one(w, i, e) for i in range(len(m['layers'])) for e in range(m['count']))
    size = write_large(o.file, m, experts, o.positions, text, note)
    log(f'{o.file}: {size / 1e9:.2f} GB')


if __name__ == '__main__':
    sys.exit(main())
