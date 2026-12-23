"""Compresses DeepSeek-V4-Flash (284 billion numbers) on one GPU. See README.md.

    deepseek.py check MODEL --data TEXTS.npz                              the loss of the original
    deepseek.py statistics MODEL --data TEXTS.npz --statistics FILE.pt
    deepseek.py run MODEL --data TEXTS.npz --statistics FILE.pt --parts FOLDER

The states of all texts are in main memory (100 GB), the weights of two layers and what the experts of a layer need are on
the GPU (70 GB). Finished layers stay in the folder: a run that has ended early goes on after the last one of them."""
import argparse
import concurrent.futures
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

import compress
from compress import (Matrix, Output, Report, Sums, Table, chunks, dev, factor, fisher, fit, groups, level, log, nest,
                      pairs, spread)
from zerodram.large import speeds

BRANCHES, FREE, SOFT = 4, 448, 1e-6
TYPES = dict(F8_E4M3=torch.float8_e4m3fn, F8_E8M0=torch.uint8, I8=torch.uint8, BF16=torch.bfloat16, F32=torch.float32,
             I32=torch.int32, I64=torch.int64)
# Dimensions of a rotated vector: 32 pairs, here 16 first parts, their 16 second parts, and the same again.
TURNED = (torch.arange(64).view(2, 16, 2).transpose(1, 2)).flatten()


class Files:
    pool = concurrent.futures.ThreadPoolExecutor(12)

    def __init__(self, path):
        self.path, self.heads = path, {}
        self.config = json.load(open(f'{path}/inference/config.json'))
        self.where = json.load(open(f'{path}/model.safetensors.index.json'))['weight_map']

    def __contains__(self, name):
        return name in self.where

    def raw(self, name, into=None):
        """A tensor as it is in the file, in main memory."""
        f = self.where[name]
        if f not in self.heads:
            fd = os.open(f'{self.path}/{f}', os.O_RDONLY)
            n = int.from_bytes(os.pread(fd, 8, 0), 'little')
            self.heads[f] = fd, 8 + n, json.loads(os.pread(fd, n, 8))
        fd, start, head = self.heads[f]
        a, b = head[name]['data_offsets']
        x = torch.empty(b - a, dtype=torch.uint8) if into is None else into.view(-1)
        view, done = memoryview(x.numpy()), 0
        while done < b - a:
            done += os.preadv(fd, [view[done:]], start + a + done)
        return x.view(TYPES[head[name]['dtype']]).view(head[name]['shape']) if into is None else into

    def __call__(self, name, where=dev):
        """[outputs, inputs] with 32 bits."""
        w = self.raw(name).to(where).float()
        scale = name.removesuffix('weight') + 'scale'
        if name.endswith('.weight') and scale in self:
            s = self.raw(scale).to(where)
            w.view(s.shape[0], 128, s.shape[1], 128).mul_(torch.exp2(s.float() - 127)[:, None, :, None])
        return w


def table4():
    """The two numbers of every byte, the first one in the low bits."""
    one = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    one = torch.cat([one, -one])
    return torch.stack([one.repeat(16), one.repeat_interleave(16)], 1).to(dev)


class Layer:
    """Matrices are [inputs, outputs]. A: what is computed from the inputs of the attention. B: queries, and those for the
    choice among the older vectors. OA [8, 4096, 1024] and OB: the way back. HA, HF: weights of the branches. R: router.
    The shared expert is the last one."""

    def __init__(self, files, net, i):
        p, c = f'layers.{i}.', files.config
        t = lambda name: files(p + name)
        self.kind = c['compress_ratios'][i]
        self.sizes = dict(q=net.Q, kv=net.HD)
        x = [t('attn.wq_a.weight'), t('attn.wkv.weight')]
        fast = net.fast
        self.qn, self.kn = t('attn.q_norm.weight'), t('attn.kv_norm.weight')[fast]
        self.sink = t('attn.attn_sink')
        x[1] = x[1][fast]
        twice = lambda w, order: w.unflatten(0, (-1, len(order)))[:, order].flatten(0, 1)
        if self.kind:
            x += [twice(t(f'attn.compressor.{k}.weight'), fast) for k in ('wkv', 'wgate')]
            self.sizes.update(ckv=len(x[2]), cg=len(x[3]))
            self.place = twice(t('attn.compressor.ape').T, fast).T
            self.cn = t('attn.compressor.norm.weight')[fast]
        if self.kind == 4:
            q = 'attn.indexer.'
            x += [t(q + 'weights_proj.weight')] + [twice(t(q + f'compressor.{k}.weight'), net.small)
                                                   for k in ('wkv', 'wgate')]
            self.sizes.update(iw=len(x[4]), ikv=len(x[5]), ig=len(x[6]))
            self.iplace, self.icn = twice(t(q + 'compressor.ape').T, net.small).T, t(q + 'compressor.norm.weight')[net.small]
        self.A = torch.cat(x).T.contiguous()
        x = [twice(t('attn.wq_b.weight'), fast)] + \
            ([twice(t('attn.indexer.wq_b.weight'), net.small)] if self.kind == 4 else [])
        self.B = torch.cat(x).T.contiguous()
        self.OA = t('attn.wo_a.weight').unflatten(0, (net.groups, -1)).transpose(1, 2)
        self.OA = self.OA.unflatten(1, (-1, net.HD))[:, :, fast].flatten(1, 2).contiguous()
        self.OB = t('attn.wo_b.weight').T.contiguous()
        self.n1, self.n2 = t('attn_norm.weight'), t('ffn_norm.weight')
        self.HA, self.HF = (self.mixing(t, k) for k in ('hc_attn', 'hc_ffn'))
        self.R = t('ffn.gate.weight').T.contiguous()
        self.hash = files.raw(p + 'ffn.gate.tid2eid').long().to(dev) if p + 'ffn.gate.tid2eid' in files else None
        self.bias = None if self.hash is not None else t('ffn.gate.bias')
        self.shared = [torch.cat([t('ffn.shared_experts.w1.weight'), t('ffn.shared_experts.w3.weight')]),
                       t('ffn.shared_experts.w2.weight')]
        E, h, D = net.E, net.hidden, net.D
        self.mc, self.ms = torch.empty(E, 2 * h, D // 2, dtype=torch.uint8), torch.empty(E, 2 * h, D // 32, dtype=torch.uint8)
        self.dc, self.ds = torch.empty(E, D, h // 2, dtype=torch.uint8), torch.empty(E, D, h // 32, dtype=torch.uint8)

        def one(e):
            q = p + f'ffn.experts.{e}.'
            for name, codes, scales in (('w1', self.mc[e, :h], self.ms[e, :h]), ('w3', self.mc[e, h:], self.ms[e, h:]),
                                        ('w2', self.dc[e], self.ds[e])):
                files.raw(q + name + '.weight', codes)
                files.raw(q + name + '.scale', scales)
        list(Files.pool.map(one, range(E)))
        for k in ('mc', 'ms', 'dc', 'ds'):
            setattr(self, k, getattr(self, k).to(dev))
        self.resid = torch.arange(D, device=dev)
        self.hidden = torch.arange(h, device=dev).expand(E + 1, h)
        self.mask = net.mask(self)

    @staticmethod
    def mixing(t, name):
        """Outputs: how much of every branch goes into a block, how much of its result into every branch, and [from, to]
        between the branches. With the factors included."""
        w, s, b = t(name + '_fn'), t(name + '_scale'), t(name + '_base')
        if len(s) == 3:
            s = s.repeat_interleave(torch.tensor([4, 4, 16], device=dev))
        return (w * s[:, None]).T.contiguous(), b

    def reorder(self, net, resid, value, hidden):
        """New numbers for the dimensions of the residual stream [D], of keys and values [HD], of the hidden units
        [E+1, h]."""
        self.resid, self.hidden = resid, hidden
        twice = lambda n, at: at + (torch.arange(n, device=dev)[:, None] * net.HD + value).flatten()
        order, at = [torch.arange(net.Q, device=dev)], net.Q
        for k in ('kv', 'ckv', 'cg'):
            if k in self.sizes:
                order.append(twice(self.sizes[k] // net.HD, at))
                at += self.sizes[k]
        order.append(torch.arange(at, self.A.shape[1], device=dev))
        self.A = self.A[resid][:, torch.cat(order)]
        self.kn = self.kn[value]
        if self.kind:
            self.cn, self.place = self.cn[value], self.place[:, twice(self.place.shape[1] // net.HD, 0)]
        n = net.H * net.HD
        self.B = self.B[:, torch.cat([twice(net.H, 0), torch.arange(n, self.B.shape[1], device=dev)])]
        self.OA = self.OA[:, twice(self.OA.shape[1] // net.HD, 0)]
        self.OB, self.n1, self.n2, self.R = self.OB[:, resid], self.n1[resid], self.n2[resid], self.R[resid]
        four = (torch.arange(BRANCHES, device=dev)[:, None] * net.D + resid).flatten()
        self.HA, self.HF = ((w[four], b) for w, b in (self.HA, self.HF))

    def open(self, codes, scales):
        return compress_table[codes.int()].flatten(-2) * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)

    def m(self, e):
        w = self.shared[0] if e == len(self.mc) else self.open(self.mc[e], self.ms[e])
        return w[pairs(self.hidden[e])][:, self.resid].T.contiguous()

    def d(self, e):
        w = self.shared[1] if e == len(self.dc) else self.open(self.dc[e], self.ds[e])
        return w[self.resid][:, self.hidden[e]].T.contiguous()


compress_table = table4()


class Loader:
    """Layers in some order, the next one is read ahead."""

    def __init__(self, files, net, order):
        self.files, self.net, self.order = files, net, list(order)
        self.pool = concurrent.futures.ThreadPoolExecutor(1)

    def __iter__(self):
        load = lambda k: self.pool.submit(Layer, self.files, self.net, self.order[k])
        wait = load(0)
        for k, i in enumerate(self.order):
            layer = wait.result()
            wait = load(k + 1) if k + 1 < len(self.order) else None
            yield i, layer
            del layer
        self.pool.shutdown()


class Net:
    def __init__(self, c, T):
        self.D, self.Q, self.H, self.HD, self.T = c['dim'], c['q_lora_rank'], c['n_heads'], c['head_dim'], T
        self.groups, self.window, self.eps = c['o_groups'], c['window_size'], 1e-6
        self.E, self.top, self.hidden = c['n_routed_experts'], c['n_activated_experts'], c['moe_inter_dim']
        self.scale, self.limit, self.count = c['route_scale'], c['swiglu_limit'], c['n_layers']
        self.fast = torch.cat([torch.arange(FREE), FREE + TURNED]).to(dev)
        self.small = torch.cat([torch.arange(64), 64 + TURNED]).to(dev)
        stretch = c['rope_factor'], c['original_seq_len'], c['beta_fast'], c['beta_slow']
        self.speeds = speeds(c['rope_theta'], 64), speeds(c['compress_rope_theta'], 64, stretch)
        self.turns = [torch.stack([f(torch.arange(T, device=dev)[:, None] * torch.as_tensor(s, device=dev)).float()
                                   for f in (torch.cos, torch.sin)]).view(2, T, 2, 16) for s in self.speeds]

    def rms(self, x):
        return (x.square().mean(-1, keepdim=True) + self.eps).sqrt()

    def norm(self, x):
        return x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt()

    def mix(self, H, m):
        """H [N, 4, D]. Returns what goes into the block, the weights of its result [N, 4], and those between branches."""
        w = self.norm(H.flatten(1)) @ m[0] + m[1]
        before, after, c = w[:, :4].sigmoid() + SOFT, 2 * w[:, 4:8].sigmoid(), w[:, 8:].view(-1, 4, 4)
        c = c.softmax(-1) + SOFT
        c = c / (c.sum(1, keepdim=True) + SOFT)
        for _ in range(19):
            c = c / (c.sum(2, keepdim=True) + SOFT)
            c = c / (c.sum(1, keepdim=True) + SOFT)
        return (before[..., None] * H).sum(1), after, c

    def join(self, y, H, after, c):
        return after[..., None] * y[:, None] + torch.einsum('njk,njd->nkd', c, H)

    def turn(self, x, turn, back=False):
        """Rotates the last 64 dimensions. turn: cosines and sines [2, .., 2, 16]."""
        u, v = x[..., -64:].unflatten(-1, (2, 2, 16)).unbind(-2)
        c, s = turn[0], -turn[1] if back else turn[1]
        return torch.cat([x[..., :-64], torch.stack([u * c - v * s, v * c + u * s], -2).flatten(-3)], -1)

    def pool(self, v, gate, place, n, turn, ratio):
        """One vector for every group of tokens, with the group before if there are two halves. v, gate [b, T, d or 2d]"""
        G, d = v.shape[1] // ratio, len(n)
        v, gate = (x[:, :G * ratio].unflatten(1, (G, ratio)) for x in (v, gate))
        gate = gate + place
        if v.shape[-1] > d:
            early = lambda x, fill: F.pad(x[:, :-1, :, :d], (0, 0, 0, 0, 1, 0), value=fill)
            v = torch.cat([early(v, 0.), v[..., d:]], 2)
            gate = torch.cat([early(gate, -torch.inf), gate[..., d:]], 2)
        return self.turn(self.norm((v * gate.softmax(2)).sum(2)) * n, turn[:, :G * ratio:ratio])

    def mask(self, L):
        """[T * heads, vectors + 1]: what every query may see, and the score of the empty vector behind them."""
        t = torch.arange(self.T, device=dev)[:, None]
        see = (t.T <= t) & (t.T > t - self.window)
        if L.kind:
            see = torch.cat([see, torch.arange(self.T // L.kind, device=dev) < (t + 1) // L.kind], 1)
        m = torch.zeros(see.shape, device=dev).masked_fill(~see, -torch.inf).repeat_interleave(self.H, 0)
        return torch.cat([m, L.sink.repeat(self.T)[:, None]], 1)

    def parts(self, ya, L):
        return dict(zip(L.sizes, ya.view(-1, self.T, ya.shape[-1]).split(list(L.sizes.values()), -1)))

    def attention(self, ya, L, product, cache=lambda x: x):
        """ya: x @ A. product: a function for the queries. Returns what goes back [N, H * HD]."""
        p, turn = self.parts(ya, L), self.turns[L.kind > 0]
        kv = self.turn(self.norm(p['kv']) * L.kn, turn)
        if L.kind:
            kv = torch.cat([kv, self.pool(p['ckv'], p['cg'], L.place, L.cn, turn, L.kind)], 1)
        kv = F.pad(cache(kv), (0, 0, 0, 1))[:, None]
        q = product(self.queries(p['q'].flatten(0, 1), L))[:, :self.H * self.HD]
        q = self.turn(self.norm(q.view(-1, self.T, self.H, self.HD)), turn[:, :, None])
        o = F.scaled_dot_product_attention(q.flatten(1, 2)[:, None], kv, kv, attn_mask=L.mask)
        return self.turn(o.view(-1, self.T, self.H, self.HD), turn[:, :, None], True).view(-1, self.H * self.HD)

    def queries(self, q, L):
        return self.norm(q) * L.qn

    def back(self, o, L):
        """The first of the two products after the attention."""
        return torch.einsum('ngk,gkr->ngr', o.unflatten(1, (self.groups, -1)), L.OA).flatten(1)

    def weights(self, logits, idx):
        s = F.softplus(logits).sqrt().gather(1, idx)
        return s / s.sum(1, keepdim=True) * self.scale

    def route(self, logits, L, ids):
        """Experts [N, top + 1] and their weights. The last one is the shared one."""
        idx = L.hash[ids] if L.hash is not None else (F.softplus(logits).sqrt() + L.bias).topk(self.top, -1)[1]
        w = self.weights(logits, idx)
        return F.pad(idx, (0, 1), value=self.E), F.pad(w, (0, 1), value=1.)

    def gated(self, y):
        g, u = y.unflatten(-1, (-1, 2, 16)).unbind(-2)
        return (F.silu(g.clamp(max=self.limit)) * u.clamp(-self.limit, self.limit)).flatten(-2)

    def mixture(self, z, L, idx, share):
        out = torch.zeros_like(z)
        for e, (row, slot) in enumerate(groups(idx, self.E + 1)):
            if len(row):
                out.index_add_(0, row, self.gated(z[row] @ L.m(e)) @ L.d(e) * share[row, slot, None])
        return out

    def first(self, L, H):
        """The half with the attention."""
        x, after, c = self.mix(H, L.HA)
        o = self.attention(self.norm(x) * L.n1 @ L.A, L, lambda q: q @ L.B)
        return self.join(self.back(o, L) @ L.OB, H, after, c)

    def layer(self, L, H, ids):
        H = self.first(L, H)
        x, after, c = self.mix(H, L.HF)
        z = self.norm(x) * L.n2
        return self.join(self.mixture(z, L, *self.route(z @ L.R, L, ids)), H, after, c)


class Head:
    def __init__(self, files, net, table=None):
        w, s, b = files('hc_head_fn'), files('hc_head_scale'), files('hc_head_base')
        self.fn, self.net = ((w * s).T.contiguous(), b), net
        self.last = files('norm.weight')

    def reorder(self, resid):
        four = (torch.arange(BRANCHES, device=dev)[:, None] * self.net.D + resid).flatten()
        self.fn, self.last = (self.fn[0][four], self.fn[1]), self.last[resid]

    def __call__(self, H):
        """The state that the last table of tokens gets, before the norm."""
        w = (self.net.norm(H.flatten(1)) @ self.fn[0] + self.fn[1]).sigmoid() + SOFT
        return (w[..., None] * H).sum(1)


def answers(files):
    """The numbers of the tokens of an answer to an exam question."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(files.path)
    code = lambda x: tok('B\nAnswer: ' + x, add_special_tokens=False)['input_ids'][-3:]
    x = [code(a) for a in 'ABCD']
    assert all(y[:2] == x[0][:2] for y in x) and len({y[2] for y in x}) == 4
    compress.EXAM = x[0][0], x[0][1], tuple(y[2] for y in x)


def check(files, ids, names, layers=0):
    net = Net(files.config, ids.shape[1])
    ids = torch.as_tensor(ids, device=dev).long()
    H = files('embed.weight')[ids.flatten()][:, None].repeat(1, BRANCHES, 1).bfloat16()
    start = time.time()
    for i, L in Loader(files, net, range(layers or net.count)):
        for s in chunks(len(ids), 8):
            s = slice(s.start * net.T, s.stop * net.T)
            H[s] = net.layer(L, H[s].float(), ids.flatten()[s]).bfloat16()
        if i % 6 == 0 or i + 1 == net.count:
            log(f'layer {i}: {net.rms(H[:4096].float()).mean():.3f}, {time.time() - start:.0f} s, '
                f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    head = Head(files, net)
    X = torch.cat([head(H[s].float()) for s in chunks(len(H), 1 << 14)])
    end = files('head.weight'), head.last
    compress.compare(end, end, net, X, X, ids.flatten(), names)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('what', choices=['check', 'statistics', 'run'])
    p.add_argument('model', help='folder of the original')
    p.add_argument('--data', help='texts of texts.py')
    p.add_argument('--length', type=int, default=1024, help='tokens of a text')
    p.add_argument('--tests', type=int, default=2, help='texts of every kind for the test')
    p.add_argument('--exam', type=int, default=24, help='texts with exam questions for the test')
    p.add_argument('--layers', type=int, default=0, help='stop after so many layers')
    o = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    files, data = Files(o.model), np.load(o.data)
    answers(files)
    names = data['names']
    pick = [i for i, x in enumerate(names) if list(names[:i]).count(x) < (o.exam if x == 'mmlu' else o.tests)]
    test, names = data['test'][pick, :o.length], names[pick]
    if o.what == 'check':
        return check(files, test, names, o.layers)


if __name__ == '__main__':
    main()
