"""Compresses DeepSeek-V4-Flash (284 billion numbers) on one GPU. See README.md.

    deepseek.py check MODEL --data TEXTS.npz                              the loss of the original
    deepseek.py statistics MODEL --data TEXTS.npz --statistics FILE.pt
    deepseek.py run MODEL --data TEXTS.npz --statistics FILE.pt --parts FOLDER
    deepseek.py join MODEL --parts FOLDER --out FILE.zdram
    deepseek.py compare MODEL --keep FILE.pt --file FILE.zdram            the engine against the original, --keep: from run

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
    """The loss of the original. Some texts begin again after 509 tokens: then a model has to look far back."""
    net, far = Net(files.config, ids.shape[1]), 509
    again = np.stack([np.tile(r[:far], 3)[:net.T] for r in ids[:12]])
    ids = np.concatenate([ids, again])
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
    end, n = (files('head.weight'), head.last), len(names)
    compress.compare(end, end, net, X[:n * net.T], X[:n * net.T], ids[:n].flatten(), names)
    for r in range(n, len(ids)):
        s = slice(r * net.T, (r + 1) * net.T)
        lp = (net.norm(X[s]) * end[1] @ end[0].T).log_softmax(-1)[:-1].gather(1, ids[r, 1:, None])[:, 0]
        log(f'text {names[r - n]}: loss {-lp[:far - 1].mean():.3f}, again {-lp[far + 8:].mean():.4f}')


# ------------------------------------------------------------------------------------------------------ statistics
def statistics(files, ids, out, layers=0, batch=8):
    """Fisher information of the outputs of all products, moments of the inputs, orders of the dimensions. ids [rows, T]
    """
    net = Net(files.config, ids.shape[1])
    T, D, E, count = net.T, net.D, net.E + 1, layers or net.count
    ids = torch.as_tensor(ids, device=dev).long().flatten()
    N, S, start = len(ids), {}, time.time()
    parts = chunks(N, batch * T)
    states = [files('embed.weight')[ids][:, None].repeat(1, BRANCHES, 1).bfloat16().cpu()]

    def halves(L, h, seen=lambda k, x: None):
        """The states after the attention, and what the experts get."""
        x, after, c = net.mix(h, L.HA)
        x = net.norm(x) * L.n1
        seen(1, x)

        def product(q):
            seen(5, q)
            return q @ L.B
        o = net.attention(x @ L.A, L, product)
        seen(3, o)
        y = net.back(o, L)
        seen(4, y)
        h = net.join(y @ L.OB, h, after, c)
        x, after, c = net.mix(h, L.HF)
        z = net.norm(x) * L.n2
        seen(2, z)
        return h, z, after, c

    for i, L in Loader(files, net, range(count)):
        z = {}

        def seen(k, x):
            z[f'z{k}'] = z.get(f'z{k}', 0) + x.square().sum(0) / N
            z[f'u{k}'] = z.get(f'u{k}', 0) + x.sum(0) / N
        h, x, after, c = (torch.cat(v) for v in zip(*[halves(L, states[-1][s].to(dev).float(), seen) for s in parts]))
        idx, share = net.route(x @ L.R, L, ids)
        states.append(net.join(net.mixture(x, L, idx, share), h, after, c).bfloat16().cpu())
        S['routes', i] = idx[:, :net.top].to(torch.uint8).cpu()
        S.update({(k, i): v for k, v in z.items()})
        del h, x, after, c
        if i % 4 == 3:
            log(f'forward {i + 1}, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    head, table = Head(files, net), files('head.weight')
    gen = torch.Generator(dev).manual_seed(0)
    G, wide, second, nll = torch.empty(N, BRANCHES, D, device=dev), torch.zeros(len(table), device=dev), 0, 0.
    want, last = torch.roll(ids.view(-1, T), -1, 1).flatten(), states.pop()
    for s in chunks(N, 2048):
        h = last[s].to(dev).float().requires_grad_()
        with torch.enable_grad():
            x = net.norm(head(h)) * head.last
        y = x.detach()
        second = second + y.T @ y
        lp = (y @ table.T).log_softmax(-1)
        nll -= lp.gather(1, want[s, None]).sum().item()
        p = lp.exp()
        wide += (p * (1 - p)).sum(0)
        G[s] = torch.autograd.grad(x, h, p @ table - table[torch.multinomial(p, 1, generator=gen)[:, 0]])[0]
    log(f'mean loss of the text {nll / N:.4f}')
    S['p'], S['head'], S['N'] = wide / N, second / N, N
    del table, last
    ins, outs = 0, 0
    for i, L in Loader(files, net, range(count - 1, -1, -1)):
        zero = lambda *n: torch.zeros(*n, device=dev)
        before = states.pop()
        z, after = (torch.cat(v) for v in zip(*[halves(L, before[s].to(dev).float())[1:3] for s in parts]))
        idx, share = net.route(z @ L.R, L, ids)
        # the experts, forwards and backwards. f: their result, gz, gw: gradients of their inputs and weights
        g, f, gz, gw = torch.einsum('nb,nbd->nd', after, G), torch.zeros_like(z), torch.zeros_like(z), zero(*share.shape)
        gm, gd, hid, uses, power = zero(E, 2 * net.hidden), zero(E, D), zero(E, net.hidden), zero(E), zero(E)
        for e, (row, slot) in enumerate(groups(idx, E)):
            if not len(row):
                continue
            M, W, w = L.m(e), L.d(e), share[row, slot][:, None]
            a, u = (z[row] @ M).unflatten(-1, (-1, 2, 16)).unbind(-2)
            b, v = a.clamp(max=net.limit), u.clamp(-net.limit, net.limit)
            x = (F.silu(b) * v).flatten(-2)
            hid[e] = x.square().sum(0)
            x, gr = x @ W, g[row]
            gw[row, slot] = (gr * x).sum(1)
            f.index_add_(0, row, x * w)
            uses[e], power[e], gd[e] = len(row), w.square().sum(), (w.square() * gr.square()).sum(0)
            back, up = (gr * w @ W.T).unflatten(-1, (-1, 16)), b.sigmoid()
            x = torch.stack([back * v * up * (1 + b * (1 - up)) * (a < net.limit),
                             back * F.silu(b) * (u.abs() < net.limit)], -2).flatten(-3)
            gm[e] = x.square().sum(0)
            gz.index_add_(0, row, x @ M.T)
        sums = {}
        for s in parts:
            h, keep = before[s].to(dev).float().requires_grad_(), {}
            with torch.enable_grad():
                x, after, c = net.mix(h, L.HA)
                ya = net.norm(x) * L.n1 @ L.A

                def product(q):
                    keep['b'] = q @ L.B
                    return keep['b']
                yo = net.back(net.attention(ya, L, product), L)
                yb = yo @ L.OB
                h1 = net.join(yb, h, after, c)
                x, after, c = net.mix(h1, L.HF)
                x = net.norm(x) * L.n2
                logits = x @ L.R
                w = net.weights(logits, idx[s, :net.top])
                h2 = net.join(f[s], h1, after, c)
            got = torch.autograd.grad([h2, x, w], [h, ya, keep['b'], yo, yb, logits], [G[s], gz[s], gw[s, :net.top]])
            G[s] = got[0]
            for k, v in zip(('ga', 'gb', 'go', 'gx', 'gr'), got[1:]):
                sums[k] = sums.get(k, 0) + v.square().sum(0) / N
            del got, h, h1, h2, x, ya, yo, yb, logits, w, keep, after, c
        s = sums | dict(gm=gm / N, gd=gd / N, uses=uses, power=power, hid=hid / uses.clamp(min=1)[:, None])
        S.update({(k, i): v for k, v in s.items()})
        s |= {k + str(j): S[k + str(j), i] for k in 'zu' for j in range(1, 6)}
        S['value', i], S['hidden', i], x, y = orders(net, L, s)
        ins, outs = ins + x, outs + y
        del z, g, f, gz, gw, before
        if i % 4 == 0:
            log(f'backward {i}, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    G = G.sum(1)
    S['emb'], S['resid'] = G.T @ G / N, nest(outs, ins, 32)
    torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in S.items()}, out)


def orders(net, L, s):
    """Orders of the dimensions of keys and values and of the hidden units that bring small numbers together, and what the
    layer says about the order of the residual stream."""
    n = net.H * net.HD
    a = L.A * fisher(s['ga']).sqrt() * spread(s['z1'], s['u1'])
    b = level(L.B[:, :n] * fisher(s['gb'][:n]).sqrt() * spread(s['z5'], s['u5']), 0).view(-1, net.HD).mean(0)
    o = L.OA * fisher(s['go']).sqrt().view(net.groups, 1, -1) * spread(s['z3'], s['u3']).view(net.groups, -1, 1)
    o = level(o, 2).view(-1, net.HD).mean(0)
    kv = level(a[:, net.Q:net.Q + net.HD], 0)
    value = torch.cat([nest(((net.H * b + kv) / (net.H + 1))[:FREE], o[:FREE], 32), torch.arange(FREE, net.HD, device=dev)])
    ins, x = a.shape[1] * level(a, 1), L.OB * fisher(s['gx']).sqrt() * spread(s['z4'], s['u4'])
    outs = x.shape[0] * level(x, 0)
    ins += L.R.shape[1] * level(L.R * fisher(s['gr']).sqrt() * spread(s['z2'], s['u2']), 1)
    hidden, size = [], spread(s['z2'], s['u2'])
    for e in range(net.E + 1):
        m, d = L.m(e) * fisher(s['gm'][e]).sqrt() * size, L.d(e) * fisher(s['gd'][e]).sqrt() * s['hid'][e].sqrt()[:, None]
        hidden.append(nest(level(m, 0).unflatten(0, (-1, 2, 16)).sum(1).flatten(), level(d, 1), 16))
        ins += m.shape[1] * level(m, 1)
        outs += d.shape[0] * level(d, 0)
    return value, torch.stack(hidden), ins, outs


# -------------------------------------------------------------------------------------------------------- compress
def ordered(S, net, i):
    """The statistics of a layer in the order of the compressed file."""
    s = {k[0]: v.to(dev) for k, v in S.items() if isinstance(k, tuple) and k[1] == i and k[0] != 'routes'}
    r, v, h, n = S['resid'].to(dev), s['value'], s['hidden'], net.H * net.HD
    vectors = lambda x: x.unflatten(0, (-1, net.HD))[:, v].flatten()
    a, end = s['ga'], len(s['ga'])
    kind = {net.Q + net.HD: 0, net.Q + 3 * net.HD: 128}.get(end, 4)
    end = net.Q + net.HD * {0: 1, 128: 3, 4: 5}[kind]
    s['ga'] = torch.cat([a[:net.Q], vectors(a[net.Q:end]), a[end:]])
    s['gb'] = torch.cat([vectors(s['gb'][:n]), s['gb'][n:]])
    s['gx'], s['gd'], s['hid'] = s['gx'][r], s['gd'][:, r], s['hid'].gather(1, h)
    back = pairs(torch.arange(h.shape[1], device=dev)).argsort()  # where a column is now
    s['gm'] = s['gm'].gather(1, back[pairs(h)])
    return s


def pinned(*shape, dtype):
    """Main memory that the GPU reads directly. With pin_memory=True its size would be rounded up to a power of two."""
    x = torch.empty(*shape, dtype=dtype)
    torch.cuda.check_error(int(torch.cuda.cudart().cudaHostRegister(x.data_ptr(), x.numel() * x.element_size(), 0)))
    return x


def rows8(x):
    """Rows of 8-bit numbers with a size of their own, as the engine keeps them."""
    unit = x.abs().amax(-1, keepdim=True) / 127 + 1e-30
    return (x / unit).round() * unit


def small(x):
    """In main memory, with 8 bits if they are enough."""
    return x.to(torch.int8).cpu().numpy() if x.abs().max() < 128 else x.cpu().numpy()


def parts_of(m, e=0, unit=1.):
    f = lambda x: x.cpu().numpy()
    return small(m.q[e]), f(m.kind[e]), f(.25 * m.c[e] * unit), f(m.b[e] * unit)


def run(files, S, train, test, names, o):
    net = Net(files.config, train.shape[1])
    T, D, E, count = net.T, net.D, net.E + 1, o.layers or net.count
    ids = torch.as_tensor(np.concatenate([train, test]), device=dev).long().flatten()
    N, Nt = len(ids), train.size
    out = Output(o.parts) if o.parts else None
    f = lambda x: x.float().cpu().numpy()
    rate, start, step, resid = Report(), time.time(), o.step, S['resid'].to(dev)
    half = torch.bfloat16
    store = lambda: pinned(N, BRANCHES, D, dtype=half)
    X, Y = store(), store()  # teacher X, student Y
    log(f'{N} tokens, states ready after {time.time() - start:.0f} s')
    table, head, ends = files('embed.weight')[:, resid], files('head.weight')[:, resid], Head(files, net)
    ends.reorder(resid)
    likely = S['p'].to(dev).clamp(min=0) + o.floor
    whole = lambda k: S[k].to(dev)[resid][:, resid]
    first, second = Table(table, whole('emb'), likely, o), Table(head, whole('head'), likely, o)
    rate.add('t', first.bits, table.numel())
    rate.add('h', second.bits, table.numel())
    log(f'token tables: {rate}')
    near = first.table()
    for s in chunks(N, 1 << 16):
        X[s] = table[ids[s]][:, None].expand(-1, BRANCHES, -1).to(half)
        Y[s] = near[ids[s]][:, None].expand(-1, BRANCHES, -1).to(half)
    tables = (head.cpu(), ends.last), (second.table().cpu(), ends.last)
    record = dict(norm=f(ends.last * second.a), input=f(first.a), table=second.parts(), first=first.parts(),
                  mix=f(ends.fn[0]), base=f(ends.fn[1]), speeds=net.speeds, config=files.config,
                  note={k: v for k, v in vars(o).items() if k in ('step', 'dense', 'table', 'rows')})
    if out:
        pickle.dump(record, open(f'{o.parts}/whole.pickle', 'wb'), 4)
    del table, head, near, first, second
    CH, PART = chunks(Nt, 16 * T) + [slice(Nt + t.start, min(N, Nt + t.stop)) for t in chunks(N - Nt, 16 * T)], 1 << 15
    unit = lambda imp: .5 / imp.sqrt()
    room = lambda n=D: torch.empty(N, n, dtype=half, device=dev)
    up_ = lambda x: x.to(dev, non_blocking=True).float()

    for i, L in Loader(files, net, range(count)):
        tick, laps = time.time(), []

        def lap(name):
            torch.cuda.synchronize()
            laps.append(f'{name} {time.time() - tick - sum(x for _, x in times):.0f}')
            times.append((name, time.time() - tick - sum(x for _, x in times)))
        times = []
        torch.cuda.reset_peak_memory_stats()
        s = ordered(S, net, i)
        L.reorder(net, resid, s['value'], s['hidden'])
        lap('load')

        def product(part, m, W0, imp, pull=None):
            """Fits and rounds matrices [E, inputs, outputs]. imp: importance of the outputs."""
            m = m if isinstance(m, list) else [m]
            xx, xy, mx, my = (torch.stack(v) for v in zip(*[x.moments() for x in m]))
            unused = imp <= 0
            if unused.any():  # outputs that short texts do not use: the same relative error as the others
                size = ((xx @ W0) * W0).sum(1)
                imp = torch.where(unused, (imp * size)[~unused].median() / size, imp)
            W, U = fit(xx, xy, W0, o.damp, pull or o.damp)
            p = Matrix(W, U, o.dense * step * U.diagonal(dim1=1, dim2=2), unit(imp), o.lam)
            rate.add(part, p.bits.sum(), W0.numel())
            return p.center(mx, my)

        # what the attention receives
        xs, xt, after, c = room(), room(), room(2 * 4), torch.empty(N, 2, 4, 4, device=dev)
        for t in CH:
            for j, (Z, to) in enumerate(((Y, xs), (X, xt))):
                x, w, c[t, j] = net.mix(up_(Z[t]), L.HA)
                to[t], after[t, 4 * j:4 * j + 4] = (net.norm(x) * L.n1).to(half), w.to(half)
        lap('mix')
        m = Sums(*L.A.shape)
        for t in CH:
            if t.start < Nt:
                m.add(xs[t].float(), xt[t].float() @ L.A)
        seen = s['ga'] > 0
        imp = torch.where(seen, s['ga'] + .1 * s['ga'][seen].mean(), 0.)
        fa = product('a', m, L.A[None], imp[None])
        # queries
        m = Sums(*L.B.shape)
        for t in CH:
            if t.start < Nt:
                m.add(net.queries(fa(xs[t].float())[:, :net.Q], L), net.queries(xt[t].float() @ L.A[:, :net.Q], L) @ L.B)
        seen = s['gb'] > 0
        imp = torch.where(seen, s['gb'] + .1 * s['gb'][seen].mean(), 0.)
        fb = product('b', m, L.B[None], imp[None])
        lap('ab')
        # the way back
        m, zt, size = [Sums(*L.OA.shape[1:]) for _ in range(net.groups)], room(), torch.empty(N, device=dev)
        student = lambda t: net.attention(fa(xs[t].float()), L, fb, rows8)
        for t in CH:
            y = net.back(net.attention(xt[t].float() @ L.A, L, lambda q: q @ L.B), L)
            if t.start < Nt:
                for g, (x, z) in enumerate(zip(student(t).chunk(net.groups, 1), y.chunk(net.groups, 1))):
                    m[g].add(x, z)
                del x, z
            want = net.join(y @ L.OB, up_(X[t]), after[t, 4:].float(), c[t, 1])
            X[t] = want.to(half)
            zt[t], size[t] = (net.norm(net.mix(want, L.HF)[0]) * L.n2).to(half), want.square().mean((1, 2))
            del y, want
        fo = product('o', m, L.OA, fisher(s['go'].view(net.groups, -1)))
        lap('o')
        # its last product: towards the states of the teacher
        del xt
        m, ys = Sums(*L.OB.shape), room(L.OB.shape[0])
        after2, c2 = room(4), torch.empty(N, 4, 4, device=dev)
        for t in CH:
            y = student(t)
            y = torch.cat([fo(x, g) for g, x in enumerate(y.chunk(net.groups, 1))], 1)
            ys[t] = y.to(half)
            if t.start < Nt:
                w = after[t, :4].float()
                left = up_(X[t]) - torch.einsum('njk,njd->nkd', c[t, 0], up_(Y[t]))
                p = w.square().sum(1)
                left = torch.einsum('nb,nbd->nd', w, left) / (p + 1e-3 * p.mean())[:, None]
                m.add(y, left, p / p.mean() * (size[t].mean() / size[t]))
        fx = product('x', m, L.OB[None], fisher(s['gx'])[None], o.pull)
        del xs
        zs = room()
        for t in CH:
            h = net.join(fx(ys[t].float()), up_(Y[t]), after[t, :4].float(), c[t, 0])
            Y[t] = h.to(half)
            x, w, c2[t] = net.mix(h, L.HF)
            zs[t], after2[t] = (net.norm(x) * L.n2).to(half), w.to(half)
        lap('x')
        del ys, after, c, m
        # routes
        m = Sums(D, L.R.shape[1])
        for t in CH:
            if t.start < Nt:
                m.add(zs[t].float(), zt[t].float() @ L.R)
        base, xy, mean, my = m.moments()
        W, U = fit(base[None], xy[None], L.R[None], o.damp, o.damp)
        common = step * U.diagonal(dim1=1, dim2=2)  # the scales of the inputs, the same for all experts
        fr = Matrix(W, U, common, o.router * unit(fisher(s['gr']))[None], o.lam, True).center(mean[None], my[None])
        rate.add('r', fr.bits.sum(), L.R.numel())
        idx, share = net.route(torch.cat([fr(zs[t].float()) for t in CH]), L, ids)
        ix, sx = net.route(torch.cat([zt[t].float() @ L.R for t in CH]), L, ids)
        agree = (idx[Nt:, :net.top, None] == ix[Nt:, None, :net.top]).any(2).float().mean().item()
        rows, trows = groups(idx, E), groups(ix, E)
        uses = torch.tensor([(r < Nt).sum().item() for r, _ in rows], device=dev).float()
        h, w = net.hidden, 2 * net.hidden
        # importance of the columns: given that the expert is used, times how often that is
        ns, power, gm = s['uses'], s['power'], s['gm'] * S['N']
        x = gm[:-1].view(E - 1, -1, 2, 16)
        typical = (x.sum((0, 1, 3)) / ns[:-1].sum() / h)[None, :, None].expand(h // 16, 2, 16).flatten()
        often = (uses / Nt).clamp(min=1 / Nt)
        cm = unit(fisher((gm + 64 * typical) / (ns[:, None] + 64)) * often[:, None])
        gd = s['gd'] * S['N']
        per = torch.where(ns > 0, power / ns.clamp(min=1), power[:-1].sum() / ns[:-1].sum())
        cd = unit(fisher(gd[:-1].sum(0) / power[:-1].sum()) * (per * often)[:, None])
        cd[-1] = unit(fisher(gd[-1] / ns[-1]))
        cm[-1], cd[-1] = (o.dense * x for x in (cm[-1], cd[-1]))
        del gm, gd, x
        # weights of the tokens: the force of the results of the experts in the states, relative to the size of these
        force = after2.float().square().sum(1)
        relative = lambda size: force / size * (Nt / (force / size)[:Nt].sum())
        near = relative(size)
        lap('r')
        # one pass over the experts of the teacher: their results with its routes, and with those of the student
        ft, fs = torch.zeros_like(zt), torch.zeros_like(zt)
        order = [slice(E - 1, E)] + chunks(E - 1, o.group)
        ms, blobs, bits_m, bits_d = {}, [None] * E, torch.zeros(E, device=dev), torch.zeros(E, device=dev)

        def gates(part):
            sums = []
            for e in range(part.start, part.stop):
                M, W = L.m(e), L.d(e)
                (row, slot), (trow, tslot) = rows[e], trows[e]
                both, at = torch.cat([row, trow]).unique(return_inverse=True)
                a, b = (torch.zeros(len(both), device=dev) for _ in 'ab')
                a[at[:len(row)]], b[at[len(row):]] = share[row, slot], sx[trow, tslot]
                m = Sums(D, w)
                for t in chunks(len(both), PART):
                    r, g = both[t], a[t]
                    y = zt[r].float() @ M
                    v = net.gated(y) @ W
                    fs.index_add_(0, r, (v * g[:, None]).to(half))
                    ft.index_add_(0, r, (v * b[t, None]).to(half))
                    k = (r < Nt) & (g > 0)
                    m.add(zs[r[k]].float(), y[k], g[k].square() * near[r[k]])
                a, b, mu, my = m.moments()
                ne = m.w**2 / max(m.w2, 1e-30)
                n0 = o.prior  # as if n0 more usual tokens agreed with the teacher
                a, b = (ne * a + n0 * base) / (ne + n0), (ne * b + n0 * base @ M) / (ne + n0)
                if ne < 1:
                    mu, my = mean, mean @ M
                sums.append((a, b, mu, my))
            return [torch.stack(v) for v in zip(*sums)]

        for part in order:
            xx, xy, mx, my = gates(part)
            W, U = fit(xx, xy, torch.stack([L.m(e) for e in range(part.start, part.stop)]), o.damp, o.damp)
            ms[part.start] = Matrix(W, U, common, cm[part], o.lam, True).center(mx, my, mean[None])
            bits_m[part] = ms[part.start].bits
            del W, U, xx, xy
        lap('m')
        # the error that is left if the experts of the student work as those of the teacher
        left = room()
        for t in CH:
            x, w4, k = net.mix(up_(X[t]), L.HF)
            want = net.join(ft[t].float(), up_(X[t]), w4, k)
            X[t], size[t] = want.to(half), want.square().mean((1, 2))
            a = after2[t].float()
            p = a.square().sum(1)
            y = torch.einsum('nb,nbd->nd', a, want - torch.einsum('njk,njd->nkd', c2[t], up_(Y[t])))
            y = (y - p[:, None] * fs[t].float()) / (p + 1e-3 * p.mean())[:, None]
            left[t] = (y * o.correct / share[t].square().sum(1, keepdim=True)).to(half)
        del ft, fs
        near = relative(size)
        lap('left')
        got = torch.zeros_like(zt)
        for part in order:
            mm, sums, hs = ms.pop(part.start), [], []
            for e in range(part.start, part.stop):
                row, slot = rows[e]
                M, W, m = L.m(e), L.d(e), Sums(h, h + D)
                hs.append([])
                for t in chunks(len(row), PART):
                    r, g = row[t], share[row[t], slot[t]]
                    v, k = net.gated(mm(zs[r].float(), e - part.start)), r < Nt
                    hs[-1].append(v if e < E - 1 else None)
                    y = net.gated(zt[r[k]].float() @ M)
                    r, g, v = r[k], g[k], v[k]
                    m.add(v, torch.cat([y, left[r].float() * g[:, None]], 1), g.square() * near[r])
                a, b, mu, my = m.moments()
                b, my = b[:, :h] @ W + b[:, h:], my[:h] @ W + my[h:]
                ne = m.w**2 / max(m.w2, 1e-30)
                n0, dia = o.prior / 4, torch.diag(s['hid'][e] + 1e-12)
                sums.append(((ne * a + n0 * dia) / (ne + n0), (ne * b + n0 * dia @ W) / (ne + n0), mu, my))
            xx, xy, mx, my = [torch.stack(v) for v in zip(*sums)]
            W, U = fit(xx, xy, torch.stack([L.d(e) for e in range(part.start, part.stop)]), o.damp, o.pull)
            p = Matrix(W, U, step * U.diagonal(dim1=1, dim2=2), cd[part], o.lam).center(mx, my)
            bits_d[part] = p.bits
            for e in range(part.start, part.stop):
                (row, slot), j = rows[e], e - part.start
                for t, v in zip(chunks(len(row), PART), hs[j]):
                    r, g = row[t], share[row[t], slot[t]]
                    v = net.gated(mm(zs[r].float(), j)) if v is None else v
                    got.index_add_(0, r, (p(v, j) * g[:, None]).to(half))
                if out:
                    size = 2.**p.a[j].max().log2().floor().item()  # numbers with 16 bits for the scales of the units
                    blobs[e] = (parts_of(mm, j), parts_of(p, j, size)[:3] + (f(p.b[j]),),
                                np.concatenate([f(p.zero[j] * p.a[j] / size), f(p.a[j] / size)]))
            del W, U, xx, xy, p, hs, mm, sums
        for k, x, n in (('m', bits_m, w * D), ('d', bits_d, h * D)):
            rate.add(k, x[:-1].sum(), (E - 1) * n)
            rate.add(k + '*', (x * uses)[:-1].sum() / uses[:-1].sum(), n)
            rate.add('s', x[-1], n)
        lap('d')
        for t in CH:
            Y[t] = net.join(got[t].float(), up_(Y[t]), after2[t].float(), c2[t]).to(half)
        if out:
            g = lambda x: f(x)
            size = fx.a[0]
            back = [(q, k, c_ * f(z), (b - f(fx.zero[0]).reshape(net.groups, -1)[j]) * f(z)) for j, ((q, k, c_, b), z) in
                    enumerate(zip([parts_of(fo, e) for e in range(net.groups)], size.view(net.groups, -1)))]
            record = dict(kind=L.kind, sizes=L.sizes, a=parts_of(fa), b=parts_of(fb), o=back, x=parts_of(fx),
                          r=parts_of(fr), n1=g(L.n1 * fa.a[0]), z1=g(fa.zero[0] * fa.a[0]), qn=g(L.qn * fb.a[0]),
                          zb=g(fb.zero[0] * fb.a[0]), ao=g(fo.a), zo=g(fo.zero * fo.a), n2=g(L.n2 * common[0]),
                          z2=g(mean * common[0]), kn=g(L.kn), sink=g(L.sink), ha=[g(x) for x in L.HA],
                          hf=[g(x) for x in L.HF], bias=None if L.bias is None else g(L.bias),
                          hash=None if L.hash is None else L.hash.to(torch.uint8).cpu().numpy(),
                          often=g(s['uses'] / S['N']))
            if L.kind:
                record.update(cn=g(L.cn), place=g(L.place))
            if L.kind == 4:
                record.update(icn=g(L.icn), iplace=g(L.iplace))
            out.layer(i, record, blobs)
        del got, left, zs, zt, rows, trows, base, blobs, after2, c2
        lap('end')
        if i % o.every == 0 or i + 1 == count:
            d = torch.cat([(up_(Y[t]) - up_(X[t])).square().sum((1, 2)) / up_(X[t]).square().sum((1, 2)) for t in CH])
            d = d.view(-1, T).mean(1)
            d, new = d[:len(train)], d[len(train):]
            asks = torch.tensor([x == 'mmlu' for x in names], device=dev)
            log(f'layer {i}: {rate} | error {d.mean():.4f} new text {new[~asks].mean():.4f} exam '
                f'{new[asks].mean():.4f} same experts {agree:.3f} | {time.time() - tick:.0f} s ({", ".join(laps)}), '
                f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    bits, weights = rate.total()
    log(f'{bits / 8e9:.3f} GB for {weights / 1e9:.2f} billion weights, {bits / weights:.3f} bits for each, '
        f'{time.time() - start:.0f} s')
    if count == net.count:
        a, b = (torch.cat([ends(up_(Z[t])) for t in CH if t.start >= Nt]) for Z in (X, Y))
        if o.keep:
            torch.save(dict(ids=ids[Nt:].cpu(), names=[str(n) for n in names], length=T, order=resid.cpu(), original=a.cpu(),
                            file=b.cpu()), o.keep)
        compress.compare(*[[x.to(dev) for x in y] for y in tables], net, a, b, ids[Nt:], names)
    if out:
        out.last.result()
        log(f'{o.parts} is complete')


def join(o):
    """Writes the file from the finished layers."""
    from zerodram.large import write_large
    from zerodram.text import from_deepseek
    start, load = time.time(), lambda k: pickle.load(open(f'{o.parts}/{k}.pickle', 'rb'))
    m, (section, new) = load('whole'), from_deepseek(f'{o.model}/tokenizer.json')
    c, count = m['config'], len([x for x in os.listdir(o.parts) if x.endswith('.npy')])
    layers, often = [], []
    for i in range(count):
        x = load(i)
        half = [x['ha'][0], x['hf'][0]] + [x[k] for k in ('n1', 'z1', 'n2', 'z2', 'qn', 'zb', 'ao', 'zo', 'kn')]
        half += [x[k] for k in ('cn', 'place', 'icn', 'iplace') if k in x]
        full = [x['ha'][1], x['hf'][1], x['sink']] + ([x['bias']] if x['hash'] is None else [])
        table = x['hash']
        if table is not None:
            table = table.copy()
            table[new] = x['hash']
        layers.append(dict(m=[x['a'], x['b'], *x['o'], x['x'], x['r']], half=half, full=full, hash=table, ratio=x['kind']))
        often.append(x['often'])
    tables = [(w, kind, scale, new[tokens]) for w, kind, scale, tokens in (m['table'], m['first'])]
    m.update(kv=1, heads=c['n_heads'], head=c['head_dim'], hidden=c['moe_inter_dim'], eps=1e-6,
             top=c['n_activated_experts'], count=c['n_routed_experts'], share=o.share, often=np.stack(often), layers=layers,
             table=tables[0], first=tables[1], speed=m['speeds'][0],
             deep=dict(query=c['q_lora_rank'], rank=c['o_lora_rank'], choice=c['index_topk'], limit=c['swiglu_limit'],
                       scale=c['route_scale'], mixer=(m['mix'], m['base']), speed=m['speeds'][1]))

    def experts():
        for i in range(count):
            with open(f'{o.parts}/{i}.experts', 'rb') as f:
                yield from (f.read(n) for n in np.load(f'{o.parts}/{i}.npy'))
    note = dict(kind='large', source=o.name or os.path.basename(o.model), license=o.license, origin=o.origin,
                changes='weights rounded and fitted anew', options=m['note'])
    size = write_large(o.out, m, experts(), o.positions, section, note, os.cpu_count())
    log(f'{o.out}: {size / 1e9:.2f} GB, {time.time() - start:.0f} s')


def against(files, o):
    """What the engine answers with the finished file, against the original."""
    from zerodram.text import from_deepseek
    k, (_, new) = torch.load(o.keep), from_deepseek(f'{o.model}/tokenizer.json')
    T, new, names = k['length'], torch.as_tensor(new.astype('i8'), device=dev), k['names'][:o.most or None]
    ids, order = k['ids'][:len(names) * T].to(dev), k['order'].to(dev)
    first = files('head.weight')[:, order], files('norm.weight')[order]
    scores = compress.engine(o.file, new[ids].view(-1, T).cpu().numpy(), o.skip)
    compress.compare(first, lambda r: scores(r)[:, new], Net(files.config, T), k['original'].to(dev), None, ids, names)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('what', choices=['check', 'statistics', 'run', 'join', 'compare'])
    p.add_argument('model', help='folder of the original')
    p.add_argument('--data', help='texts of texts.py')
    p.add_argument('--length', type=int, default=1024, help='tokens of a text')
    p.add_argument('--tests', type=int, default=2, help='texts of every kind for the test')
    p.add_argument('--exam', type=int, default=24, help='texts with exam questions for the test')
    p.add_argument('--after', type=int, default=0, help='the test takes other texts than the first ones of every kind, and '
                                                        'leaves out six times as many exam texts')
    p.add_argument('--layers', type=int, default=0, help='stop after so many layers')
    p.add_argument('--statistics', help='file of the statistics')
    p.add_argument('--rows', type=int, default=1024, help='sample texts, a multiple of 16. 64 are enough for the '
                                                          'statistics')
    p.add_argument('--parts', help='folder for finished layers')
    p.add_argument('--step', type=float, default=3.2e-6, help='harm that a rounding may do. Less makes a larger file')
    p.add_argument('--dense', type=float, default=1.5, help='times the step for the weights that every token needs')
    p.add_argument('--table', type=float, default=5e-6, help='step of the token tables')
    p.add_argument('--floor', type=float, default=4e-6, help='least importance of a token')
    p.add_argument('--router', type=float, default=.125, help='times the step for the outputs of the router')
    p.add_argument('--lam', type=float, default=.5, help='price of a bit in steps^2')
    p.add_argument('--damp', type=float, default=.1, help='pull to the original weights, and noise on the inputs')
    p.add_argument('--pull', type=float, default=.3, help='the same for what goes into the residual stream')
    p.add_argument('--prior', type=float, default=1024, help='usual tokens that count for every expert, too')
    p.add_argument('--correct', type=float, default=1, help='share of the earlier errors that a layer corrects')
    p.add_argument('--group', type=int, default=16, help='experts at the same time')
    p.add_argument('--every', type=int, default=1, help='layers between tests')
    p.add_argument('--keep', help='the last states of the test texts, written by run and read by compare')
    p.add_argument('--file', help='compare: the file')
    p.add_argument('--most', type=int, default=0, help='compare: only so many texts')
    p.add_argument('--skip', type=float, default=0, help='compare: the engine leaves out experts with a smaller part')
    p.add_argument('--out', help='the file')
    p.add_argument('--share', type=float, default=0, help='experts with a smaller part in a result are left out')
    p.add_argument('--positions', type=int, default=65536, help='longest conversation')
    p.add_argument('--name')
    p.add_argument('--license', default='MIT')
    p.add_argument('--origin', default='')
    o = p.parse_args()
    if o.what == 'join':
        return join(o)
    torch.backends.cuda.matmul.allow_tf32 = True
    files = Files(o.model)
    answers(files)
    if o.what == 'compare':
        return against(files, o)
    data = np.load(o.data)
    names = data['names']
    place = [list(names[:i]).count(x) - (6 * o.after if x == 'mmlu' else o.after) for i, x in enumerate(names)]
    pick = [i for i, x in enumerate(names) if 0 <= place[i] < (o.exam if x == 'mmlu' else o.tests)]
    test, names = data['test'][pick, :o.length], names[pick]
    if o.what == 'check':
        return check(files, test, names, o.layers)
    train = data['train'][:, :o.length]
    if o.what == 'statistics':
        return statistics(files, train[-o.rows:], o.statistics, o.layers)
    log(' '.join(f'{k}={v}' for k, v in vars(o).items()))
    run(files, torch.load(o.statistics, mmap=True), train[:o.rows], test, names, o)


if __name__ == '__main__':
    main()
