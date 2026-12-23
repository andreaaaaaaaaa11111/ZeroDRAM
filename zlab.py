"""Compresses Qwen3 models (dense and mixture of experts) layer by layer on a GPU and measures the result."""
import argparse
import concurrent.futures
import ctypes
import json
import math
import os
import pickle
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
HERE = os.path.dirname(os.path.abspath(__file__))
dev = 'cuda'


def careful(f):
    """Products in FP32, also with --fast: for what small errors could spoil."""
    def g(*a, **k):
        old, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, False
        try:
            return f(*a, **k)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
    return g


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------- weights
class Files:
    def __init__(self, path):
        self.path, self.handles = path, {}
        self.config = json.load(open(f'{path}/config.json'))
        index = f'{path}/model.safetensors.index.json'
        if os.path.exists(index):
            self.where = json.load(open(index))['weight_map']
        else:
            with safe_open(f'{path}/model.safetensors', 'pt') as f:
                self.where = {k: 'model.safetensors' for k in f.keys()}

    def __contains__(self, name):
        return name in self.where

    pool = concurrent.futures.ThreadPoolExecutor(8)

    def __call__(self, name, where=dev):
        """A tensor on a device, or copied into another tensor."""
        f = self.where[name]
        if f not in self.handles:
            self.handles[f] = safe_open(f'{self.path}/{f}', 'pt', device='cpu')
        t = self.handles[f].get_tensor(name)
        return where.copy_(t) if torch.is_tensor(where) else t.to(where)


class Gguf:
    """The weights of a GGUF file (or of its parts) under the names of the original."""
    NAMES = dict(self_attn_q_proj='attn_q', self_attn_k_proj='attn_k', self_attn_v_proj='attn_v',
                 self_attn_o_proj='attn_output', self_attn_q_norm='attn_q_norm', self_attn_k_norm='attn_k_norm',
                 input_layernorm='attn_norm', post_attention_layernorm='ffn_norm', mlp_gate='ffn_gate_inp',
                 mlp_gate_proj='ffn_gate', mlp_up_proj='ffn_up', mlp_down_proj='ffn_down')

    def __init__(self, paths, config):
        from gguf import GGUFReader
        self.items, self.config = {}, config
        for p in paths:
            self.items.update({t.name: t for t in GGUFReader(p).tensors})

    def find(self, name):
        name = name.removesuffix('.weight')
        top = {'model.embed_tokens': 'token_embd', 'lm_head': 'output', 'model.norm': 'output_norm'}
        if name in top:
            return top[name] + '.weight', None
        _, _, i, rest = name.split('.', 3)
        if '.experts.' in rest:
            _, _, e, x = rest.split('.')
            return f'blk.{i}.ffn_{x.removesuffix("_proj")}_exps.weight', int(e)
        return f'blk.{i}.{self.NAMES[rest.replace(".", "_")]}.weight', None

    def __contains__(self, name):
        return self.find(name)[0] in self.items

    def __call__(self, name, where=dev):
        from gguf import quants
        key, e = self.find(name)
        t = self.items[key]
        x = t.data if e is None else t.data[e]
        t = torch.from_numpy(np.array(quants.dequantize(x, t.tensor_type), 'f'))
        return where.copy_(t) if torch.is_tensor(where) else t.to(where)

    def size(self):
        return sum(t.n_bytes for t in self.items.values())


def pairs(order):
    """Columns of gate and up for hidden units in some order [.., h]: 16 gates, then the 16 matching columns of up."""
    x = order.view(*order.shape[:-1], -1, 16)
    return torch.stack([x, x + order.shape[-1]], -2).flatten(-3)


class Layer:
    """Matrices are [inputs, outputs]. A: queries, keys, values. M [E, D, 2h]: gate and up. D [E, h, D]. On the GPU they
    are in the order of the file: 16 cosine parts and 16 sine parts of queries and keys, 16 gates and 16 columns of up."""

    def __init__(self, files, i):
        p = f'model.layers.{i}.'
        t = lambda name: files(p + name + '.weight', 'cpu')
        self.A = torch.cat([t('self_attn.q_proj'), t('self_attn.k_proj'), t('self_attn.v_proj')]).T.contiguous()
        self.O = t('self_attn.o_proj').T.contiguous()
        self.qn, self.kn = t('self_attn.q_norm'), t('self_attn.k_norm')
        self.n1, self.n2 = t('input_layernorm'), t('post_attention_layernorm')
        if p + 'mlp.gate.weight' in files:
            E = files.config['num_experts']
            self.R = t('mlp.gate').T.contiguous()
            g = files(p + 'mlp.experts.0.gate_proj.weight', 'cpu')
            h, D = g.shape
            self.M = torch.empty(E, 2 * h, D, dtype=g.dtype)
            self.D = torch.empty(E, D, h, dtype=g.dtype)

            def one(e):
                q = p + f'mlp.experts.{e}.'
                files(q + 'gate_proj.weight', self.M[e, :h])
                files(q + 'up_proj.weight', self.M[e, h:])
                files(q + 'down_proj.weight', self.D[e])
            list(Files.pool.map(one, range(E)))
        else:
            self.R = None
            self.M = torch.cat([t('mlp.gate_proj'), t('mlp.up_proj')])[None]
            self.D = t('mlp.down_proj')[None]

    def cuda(self, net):
        for k in ('A', 'O', 'R', 'qn', 'kn', 'n1', 'n2'):
            v = getattr(self, k)
            setattr(self, k, None if v is None else v.to(dev).float())
        fast, h = net.fast, self.M.shape[1] // 2
        heads = torch.arange(net.H + 2 * net.G, device=dev)[:, None] * net.HD
        turned = torch.cat([(heads[:net.H + net.G] + fast).flatten(),
                            (heads[net.H + net.G:] + torch.arange(net.HD, device=dev)).flatten()])
        self.A, self.qn, self.kn = self.A[:, turned], self.qn[fast], self.kn[fast]
        self.M = self.M.to(dev)[:, pairs(torch.arange(h, device=dev))].transpose(1, 2).contiguous()
        self.D = self.D.to(dev).transpose(1, 2).contiguous()
        return self

    def reorder(self, net, resid, value, hidden):
        """New numbers for the dimensions of the residual stream [D], of the values [G, HD], of the hidden units [E, h].
        """
        n = (net.H + net.G) * net.HD
        first = torch.arange(net.G, device=dev)[:, None] * net.HD
        self.A = self.A[resid][:, torch.cat([torch.arange(n, device=dev), n + (first + value).flatten()])]
        s = net.H // net.G
        heads = torch.arange(net.H, device=dev)[:, None] * net.HD + value.repeat_interleave(s, 0)
        self.O, self.n1, self.n2 = self.O[heads.flatten()][:, resid], self.n1[resid], self.n2[resid]
        if self.R is not None:
            self.R = self.R[resid]
        h = hidden.shape[1]
        back = pairs(torch.arange(h, device=dev)).argsort()  # where a column is now
        for e in range(len(self.M)):
            self.M[e] = self.M[e][resid][:, back[pairs(hidden[e])]]
            self.D[e] = self.D[e][hidden[e]][:, resid]

    def m(self, e):
        return self.M[e].float()

    def d(self, e):
        return self.D[e].float()


class Loader:
    """Layers in some order, the next one is read ahead."""

    def __init__(self, files, net, order):
        self.files, self.net, self.order = files, net, list(order)
        self.pool = concurrent.futures.ThreadPoolExecutor(1)

    def __iter__(self):
        wait = self.pool.submit(Layer, self.files, self.order[0])
        for k, i in enumerate(self.order):
            layer = wait.result().cuda(self.net)
            wait = self.pool.submit(Layer, self.files, self.order[k + 1]) if k + 1 < len(self.order) else None
            yield i, layer
            del layer
        self.pool.shutdown()


# ------------------------------------------------------------------------------------------------------------- net
class Net:
    def __init__(self, c, T):
        self.H, self.G, self.D = c['num_attention_heads'], c['num_key_value_heads'], c['hidden_size']
        self.HD = c.get('head_dim') or self.D // self.H
        self.T, self.eps, self.E = T, c['rms_norm_eps'], c.get('num_experts', 0)
        self.top = c.get('num_experts_per_tok', 1)
        self.share = 0.  # the student leaves out experts with a smaller share
        x = torch.arange(self.HD // 2, device=dev).view(-1, 16)
        self.fast = torch.stack([x, x + self.HD // 2], 1).flatten()  # order of the dimensions of queries and keys
        self.theta = float(c['rope_theta'] if 'rope_theta' in c else c['rope_parameters']['rope_theta'])
        turn = torch.arange(T, device=dev)[:, None] / self.theta**(torch.arange(0, self.HD, 2, device=dev) / self.HD)
        self.cos, self.sin = turn.cos().view(T, -1, 16), turn.sin().view(T, -1, 16)
        self.cut = [self.H * self.HD, self.G * self.HD, self.G * self.HD]

    def rms(self, x):
        return (x.square().mean(-1, keepdim=True) + self.eps).sqrt()

    def turn(self, x):
        u, v = x.unflatten(-1, (-1, 2, 16)).unbind(-2)
        return torch.stack([u * self.cos - v * self.sin, v * self.cos + u * self.sin], -2).flatten(-3)

    def split(self, Y, L):
        part = lambda x, n: x.view(-1, self.T, n, self.HD).transpose(1, 2)
        q, k, v = Y.split(self.cut, -1)
        q, k, v = part(q, self.H), part(k, self.G), part(v, self.G)
        return self.turn(q / self.rms(q) * L.qn), self.turn(k / self.rms(k) * L.kn), v

    def attend(self, q, k, v):
        s = self.H // self.G
        h = F.scaled_dot_product_attention(q, k.repeat_interleave(s, 1), v.repeat_interleave(s, 1), is_causal=True)
        return h.transpose(1, 2).reshape(-1, self.H * self.HD)

    def attention(self, Y, L):
        return self.attend(*self.split(Y, L))

    def route(self, logits):
        v, i = logits.topk(self.top, -1)
        return i, v.softmax(-1)

    def student(self, logits):
        """The routes of the student. Left out: number E and share 0."""
        i, s = self.route(logits)
        out = s < self.share
        return i.masked_fill(out, self.E), s.masked_fill(out, 0.)

    def routes(self, z, L):
        """Experts [N, top] and their shares."""
        if L.R is None:
            one = torch.zeros(len(z), 1, dtype=torch.long, device=dev)
            return one, torch.ones(len(z), 1, device=dev)
        return self.route(z @ L.R)


def gated(y):
    g, u = y.unflatten(-1, (-1, 2, 16)).unbind(-2)
    return (F.silu(g) * u).flatten(-2)


def groups(idx, E):
    """For every expert the rows that use it: (rows, slot) as a list. Numbers from E on do not count."""
    flat = idx.flatten()
    order = flat.argsort(stable=True)
    ends = torch.bincount(flat, minlength=E)[:E].cumsum(0).tolist()
    top = idx.shape[1]
    out, a = [], 0
    for b in ends:
        o = order[a:b]
        out.append((o // top, o % top))
        a = b
    return out


def mixture(z, L, idx, share):
    out = torch.zeros_like(z)
    for e, (row, slot) in enumerate(groups(idx, len(L.M))):
        if len(row):
            out.index_add_(0, row, gated(z[row] @ L.m(e)) @ L.d(e) * share[row, slot, None])
    return out


def layer(net, L, x):
    """The states [N, D] after a layer."""
    x = x + net.attention(x / net.rms(x) * L.n1 @ L.A, L) @ L.O
    z = x / net.rms(x) * L.n2
    return x + mixture(z, L, *net.routes(z, L))


def chunks(n, size):
    return [slice(a, min(n, a + size)) for a in range(0, n, size)]


# ------------------------------------------------------------------------------------------------------ statistics
def fisher(g, floor=.1):
    return g + floor * g.mean(-1, keepdim=True)


def level(x, axis):
    return (x.square().mean(axis).sqrt() + 1e-12).log2()


def nest(first, second, size):
    """An order for a dimension with two uses: sorted by `first`, then every group of `size` sorted by `second`."""
    x = first.argsort(stable=True).view(-1, size)
    return x.gather(1, second[x].argsort(dim=1, stable=True)).flatten()


def spread(second, mean):
    """Size of inputs [.., 1] from their moments."""
    v = (second - mean.square()).clamp(min=0)
    return (v + .01 * v.mean()).sqrt()[:, None]


class Shapes:
    """The usual size of the dimensions of keys and values, relative to the others of a head."""

    def __init__(self):
        self.sums = [0, 0]

    def add(self, k, v):
        for i, x in enumerate((k, v)):
            self.sums[i] = self.sums[i] + x[:, :, 1:].square().sum((0, 2))

    def get(self):
        k, v = self.sums
        k = k.unflatten(-1, (-1, 2, 16)).mean(-2, keepdim=True).expand(-1, -1, 2, -1).flatten(-3)  # one for a pair
        return [(x / x.mean(1, keepdim=True)).sqrt() for x in (k, v)]


def orders(net, L, s):
    """Orders of values and hidden units that bring small numbers together, and what the layer says about the order of
    the residual stream: levels of its dimensions as inputs and as outputs, times the number of weights."""
    a = L.A * fisher(s['ga']).sqrt() * spread(s['z1'], s['u1'])
    o = L.O * fisher(s['go']).sqrt() * spread(s['z3'], s['u3'])
    G, H, HD = net.G, net.H, net.HD
    size, use = level(a[:, (H + G) * HD:], 0).view(G, HD), level(o, 1).view(G, H // G, HD).mean(1)
    value = torch.stack([nest(size[g], use[g], 32) for g in range(G)])
    ins, outs = a.shape[1] * level(a, 1), o.shape[0] * level(o, 0)
    if L.R is not None:
        ins += L.R.shape[1] * level(L.R * fisher(s['gr']).sqrt() * spread(s['z2'], s['u2']), 1)
    hidden = []
    for e in range(len(L.M)):
        m = L.m(e) * fisher(s['gm'][e]).sqrt() * spread(s['z2'], s['u2'])
        d = L.d(e) * fisher(s['gd'][e]).sqrt() * s['hid'][e].sqrt()[:, None]
        hidden.append(nest(level(m, 0).unflatten(0, (-1, 2, 16)).sum(1).flatten(), level(d, 1), 16))
        ins += m.shape[1] * level(m, 1)
        outs += d.shape[0] * level(d, 0)
    return value, torch.stack(hidden), ins, outs


def statistics(files, ids, out, layers=None, more=None, batch=16):
    """What the compression needs to know: Fisher information of the outputs of all products and of the cache, moments
    of the inputs, routes, orders of the dimensions. ids [rows, T]. more: texts for the tuning, only the answers of the
    original are kept."""
    c = files.config
    net, count = Net(c, ids.shape[1]), layers or c['num_hidden_layers']
    T, D, E = net.T, net.D, max(net.E, 1)
    ids = torch.as_tensor(ids, device=dev).long()
    N, parts = ids.numel(), chunks(len(ids), batch)
    table = files('model.embed_tokens.weight').float()
    states = [[table[ids[p].flatten()].bfloat16().cpu() for p in parts]]
    more = torch.as_tensor(more if more is not None and len(more) else ids[:0].cpu(), device=dev).long()
    extra = [table[more[p].flatten()].bfloat16() for p in chunks(len(more), 64)]  # they stay on the GPU
    del table
    S = dict(N=N)
    start = time.time()
    for i, L in Loader(files, net, range(count)):
        nxt, routes, shapes = [], [], Shapes()
        z = {k: 0 for k in ('z1', 'u1', 'z2', 'u2', 'z3', 'u3')}

        def seen(k, x):
            z[f'z{k}'] = z[f'z{k}'] + x.square().sum(0) / N
            z[f'u{k}'] = z[f'u{k}'] + x.sum(0) / N

        for b, a in enumerate(states[-1]):
            a = a.to(dev).float()
            x = a / net.rms(a) * L.n1
            seen(1, x)
            q, k, v = net.split(x @ L.A, L)
            shapes.add(k, v)
            x = net.attend(q, k, v)
            seen(3, x)
            y = a + x @ L.O
            x = y / net.rms(y) * L.n2
            seen(2, x)
            idx, share = net.routes(x, L)
            routes.append(idx.to(torch.uint8).cpu())
            nxt.append((y + mixture(x, L, idx, share)).bfloat16().cpu())
        S['routes', i], S['shape', i] = torch.cat(routes), shapes.get()
        S.update({(k, i): v for k, v in z.items()})
        states.append(nxt)
        for j, x in enumerate(extra):
            extra[j] = layer(net, L, x.float()).bfloat16()
        if i % 4 == 3:
            log(f'forward {i + 1}, {time.time() - start:.0f} s')
    head, last = last_product(files)
    gen = torch.Generator(dev).manual_seed(0)
    grads, wide, second, nll = [], torch.zeros(len(head), device=dev), 0, 0.
    S['ids'], S['want'] = torch.cat([ids, more]).cpu(), torch.cat(states[-1] + [x.cpu() for x in extra])
    del extra
    for b, a in enumerate(states.pop()):
        a = a.to(dev).float()
        r = net.rms(a)
        h = a / r * last
        second = second + h.T @ h
        g = torch.empty_like(h)
        want = torch.cat([ids[parts[b]][:, 1:], ids[parts[b]][:, :1]], 1).flatten()
        for s in chunks(len(h), 2048):
            lp = (h[s] @ head.T).log_softmax(-1)
            nll -= lp.gather(1, want[s, None]).sum().item()
            p = lp.exp()
            wide += (p * (1 - p)).sum(0)
            g[s] = p @ head - head[torch.multinomial(p, 1, generator=gen)[:, 0]]
        t = g * last / r
        grads.append((t - a / (r * r) * (t * a).mean(-1, keepdim=True)).cpu())
    log(f'mean loss of the text {nll / N:.4f}')
    S['p'], S['head'], S['last'] = wide / N, second / N, last
    del head
    ins, outs = 0, 0
    for i, L in Loader(files, net, range(count - 1, -1, -1)):
        zero = lambda *s: torch.zeros(*s, device=dev)
        ga, go, gm, gd, gr = zero(L.A.shape[1]), zero(D), zero(E, L.M.shape[2]), zero(E, D), zero(E)
        uses, power, hid = zero(E), zero(E), zero(E, L.D.shape[1])
        harm, shape = [0, 0], S['shape', i]
        for b, a in enumerate(states.pop()):
            a = a.to(dev).float().requires_grad_()
            with torch.enable_grad():
                ya = a / net.rms(a) * L.n1 @ L.A
                kv = net.split(ya, L)
                yo = net.attend(*kv) @ L.O
                y = a + yo
                z = y / net.rms(y) * L.n2
                if L.R is None:
                    logits, idx, share = None, *net.routes(z, L)
                else:
                    logits = z @ L.R
                    idx, share = net.route(logits)
                inner, rows, out_ = [], groups(idx, E), torch.zeros_like(y)
                used = [e for e in range(E) if len(rows[e][0])]
                for e in used:
                    row, slot = rows[e]
                    ym = z[row] @ L.m(e)
                    inner.append(ym)
                    h = gated(ym)
                    hid[e] += h.detach().square().sum(0)
                    out_ = out_.index_add(0, row, h @ L.d(e) * share[row, slot, None])
                y2 = y + out_
            gx = grads[b].to(dev)
            want = [a, ya, yo, kv[1], kv[2]] + ([logits] if logits is not None else []) + inner
            got = torch.autograd.grad(y2, want, gx)
            grads[b] = got[0].cpu()
            ga += got[1].square().sum(0)
            go += got[2].square().sum(0)
            for j in 0, 1:
                most = (kv[1 + j].detach() / shape[j][:, None]).abs().amax(-1, keepdim=True)
                harm[j] = harm[j] + (got[3 + j] * most).square().sum((0, 2))
            k = 5
            if logits is not None:
                gr += got[5].square().sum(0)
                k = 6
            g2 = gx.square()
            for e, gy in zip(used, got[k:]):
                row, slot = rows[e]
                gm[e] += gy.square().sum(0)
                w = share[row, slot].detach().square()
                gd[e] += w @ g2[row]
                uses[e] += len(row)
                power[e] += w.sum()
            del got, inner, y2, out_, kv
        s = dict(ga=ga / N, go=go / N, gm=gm / N, gd=gd / N, gr=gr / N, uses=uses, power=power,
                 hid=hid / uses.clamp(min=1)[:, None], harm=[x / N for x in harm])
        S.update({(k, i): v for k, v in s.items()})
        S['value', i], S['hidden', i], x, y = orders(net, L, s | {k: S[k, i] for k in ('z1', 'u1', 'z2', 'u2', 'z3', 'u3')})
        ins, outs = ins + x, outs + y
        if i % 4 == 0:
            log(f'backward {i}, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    S['emb'] = sum(g.to(dev).T @ g.to(dev) for g in grads) / N
    S['resid'] = nest(outs, ins, 32)
    cpu = lambda v: v.cpu() if torch.is_tensor(v) else [cpu(x) for x in v] if isinstance(v, list) else v
    torch.save({k: cpu(v) for k, v in S.items()}, out)


class Statistics:
    """The statistics in the order of the compressed file."""

    def __init__(self, S, net, plain=False):
        self.S, self.net = S, net
        self.resid = torch.arange(net.D, device=dev) if plain else S['resid'].to(dev)
        self.plain = plain

    def whole(self, k):
        """Second moments at the token tables."""
        return self.S[k].to(dev)[self.resid][:, self.resid]

    def layer(self, i):
        net, r = self.net, self.resid
        s = {k[0]: v.to(dev) if torch.is_tensor(v) else [x.to(dev) for x in v]
             for k, v in self.S.items() if isinstance(k, tuple) and k[1] == i and k[0] != 'routes'}
        if self.plain:
            s['value'] = torch.arange(net.HD, device=dev).expand(net.G, -1)
            s['hidden'] = torch.arange(s['hidden'].shape[1], device=dev).expand(max(net.E, 1), -1)
        v, h = s['value'], s['hidden']
        n = (net.H + net.G) * net.HD
        s['ga'] = torch.cat([s['ga'][:n], s['ga'][n:].view(net.G, -1).gather(1, v).flatten()])
        s['go'], s['gd'], s['hid'] = s['go'][r], s['gd'][:, r], s['hid'].gather(1, h)
        back = pairs(torch.arange(h.shape[1], device=dev)).argsort()
        s['gm'] = s['gm'].gather(1, back[pairs(h)])
        s['shape'][1], s['harm'][1] = s['shape'][1].gather(1, v), s['harm'][1].gather(1, v)
        return s


def widths(stats, count, bits, low=2):
    """Bits of the cache for every 4 dimensions [layers, G, 2, HD/4]: every extra bit goes where it lowers the expected
    divergence most. The error of a row is proportional to its largest entry. Returns them and the divergence."""
    harm = []
    for i in range(count):
        s = stats.layer(i)
        k, v = (h * u.square() / 6 for h, u in zip(s['harm'], s['shape']))  # of a dimension: this times 4^-bits
        k = k.unflatten(-1, (-1, 2, 16)).mean(-2, keepdim=True).expand(-1, -1, 2, -1).flatten(-3)
        harm.append(torch.stack([k, v], 1).unflatten(-1, (-1, 4)).sum(-1))
    harm = torch.stack(harm).double()
    gain = harm[..., None] * .75 * 4.**-torch.arange(low, 8, device=dev)  # of one bit more
    limit = gain.flatten().sort(descending=True)[0][min(int((bits - low) * harm.numel()), gain.numel() - 1)]
    out = low + (gain > limit).sum(-1)
    return out, (harm * 4.**-out).sum().item()


def cached(x, unit, bits):
    """Keys or values [batch, G, T, HD] as the cache returns them. unit [G, HD], bits [G, HD/4]."""
    bits = bits.repeat_interleave(4, 1).float()
    step = unit * 2.**(8 - bits)
    most = (x / (step * (2.**(bits - 1) - 1))[:, None]).abs().amax(-1, keepdim=True) + 1e-30
    step = step[:, None] * most
    return (x / step).round() * step


# -------------------------------------------------------------------------------------------------------- rounding
class Job(ctypes.Structure):
    _fields_ = [(x, ctypes.c_void_p) for x in ('W', 'U', 'a', 'c', 'q', 'err', 'kind')] + \
               [(x, ctypes.c_int) for x in ('E', 'k', 'n', 'first')] + [('lam', ctypes.c_float), ('block', ctypes.c_float)]


def kernel():
    so, src = f'{HERE}/libround.so', f'{HERE}/round.cu'
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(['nvcc', '-O3', '-shared', '-Xcompiler', '-fPIC', '-o', so, src], check=True)
    return ctypes.CDLL(so)


ROWS, lib = 64, None


@careful
def rounded(W, U, a, c, lam=.5, block=8.):
    """W [E, k, n] ~ q/4*a*c, see round.cu. U [E, k, k], a [E, k], c [E, n]. W is used up. Returns q and the formats."""
    global lib
    lib = lib or kernel()
    E, k, n = W.shape
    assert k % 4 == 0 and n % 32 == 0 and W.is_contiguous() and U.is_contiguous()
    a, c = a.expand(E, k).contiguous(), c.expand(E, n).contiguous()
    q = torch.empty(E, k, n, dtype=torch.int16, device=dev)
    kind = torch.empty(E, k // 4, n // 32, dtype=torch.uint8, device=dev)
    err = torch.empty(E, ROWS, n, device=dev)
    for f in range(0, k, ROWS):
        job = Job(W.data_ptr(), U.data_ptr(), a.data_ptr(), c.data_ptr(), q.data_ptr(), err.data_ptr(), kind.data_ptr(),
                  E, k, n, f, lam, block)
        torch.cuda.synchronize() if f == 0 else None
        if lib.zg_round(ctypes.byref(job)):
            raise RuntimeError('round.cu failed')
        e = f + ROWS
        if e < k:
            W[:, e:].baddbmm_(U[:, f:e, e:].transpose(1, 2), err, alpha=-1)
    return q, kind


def size(kind, n):
    """Bits of the packed matrices: blocks, group numbers, counters and column scales."""
    b = (kind & 15).float()
    return ((b - 1).clamp(min=0) * 128 + (b > 0) * 8 + (b > 8) * 8).sum((1, 2)) + n * 32 + n / 32 * 256


@careful
def factor(C, damp):
    """Upper U with U'U = inv(C + damp*diag(C)). C [E, k, k] is used up."""
    s = C.diagonal(dim1=1, dim2=2)
    s = torch.maximum(s, 1e-5 * s.mean(1, keepdim=True) + 1e-20).sqrt()
    C /= s[:, :, None]
    C /= s[:, None, :]
    C.diagonal(dim1=1, dim2=2).add_(damp)
    L, info = torch.linalg.cholesky_ex(C.flip(1, 2))
    if info.any():
        L = torch.linalg.cholesky(C.flip(1, 2).double()).float()
    L = torch.linalg.solve_triangular(L, torch.eye(C.shape[1], device=dev).expand_as(L), upper=False)
    return (L.flip(1, 2) / s[:, None, :]).contiguous(), s


# -------------------------------------------------------------------------------------------------------- compress
class Sums:
    """Weighted second moments of inputs x and targets y. Their means are often larger than what varies: the sums are
    those of the distances from the means of the first inputs."""

    def __init__(self, k, n):
        self.xx, self.xy = torch.zeros(k, k, device=dev), torch.zeros(k, n, device=dev)
        self.x, self.y, self.w, self.w2 = torch.zeros(k, device=dev), torch.zeros(n, device=dev), 0., 0.
        self.x0 = self.y0 = None

    def add(self, x, y, w=None):
        if not len(x):
            return
        if self.x0 is None:
            self.x0, self.y0 = x.mean(0), y.mean(0)
        x, y = x - self.x0, y - self.y0
        w = torch.ones(len(x), device=dev) if w is None else w
        root = w.sqrt()[:, None]
        self.x += w @ x
        self.y += w @ y
        x *= root
        y *= root
        self.xx.addmm_(x.T, x)
        self.xy.addmm_(x.T, y)
        self.w += w.sum().item()
        self.w2 += w.square().sum().item()

    def moments(self):
        w = max(self.w, 1e-30)
        x, y = self.x / w, self.y / w
        xx, xy = self.xx / w - x[:, None] * x, self.xy / w - x[:, None] * y
        return (xx, xy, x, y) if self.x0 is None else (xx, xy, x + self.x0, y + self.y0)


@careful
def fit(xx, xy, W0, damp, pull):
    """Least squares towards the targets, with a pull to W0. All [E, ..]. Returns W, U for the rounding, and that of the
    fit itself."""
    U, s = factor(xx.clone(), pull)
    W = U.transpose(1, 2) @ (U @ (xy + pull * s.square()[:, :, None] * W0))
    return W, U if damp == pull else factor(xx.clone(), damp)[0], U


def show(name, y, w, plain, other):
    e = lambda v: (v - y).square().mean(1) / y.square().mean()
    a, b = e(plain), e(other)
    i = b.argmax().item()
    log(f'{name}: {len(y)} samples, errors {a.mean().item():.5f} {b.mean().item():.5f}, largest {a.max().item():.4f} '
        f'{b[i].item():.4f} at {i} with weight {(w[i] / w.mean()).item():.5f}, plain {a[i].item():.5f}, target '
        f'{(y[i].square().mean() / y.square().mean()).item():.4f}')


def apart(text, make, mean, U, total, weight, most=1 << 15):
    """What the samples of a text would get from a fit without this text. A fit follows its own samples too closely, so the
    layers after it would get used to errors that are too small.

    With the inputs x and the weights w of a text and the second moments A of all texts, H = w^.5 x inv(A) x' w^.5 says how
    much the results depend on the targets of the text itself. Without it, inv(I-H) times as much would be left between
    targets and results. The errors of the rounding have the shape of inv(A), so without the text they would be inv(I-H)^.5
    times as large.

    text: numbers of the texts, ascending. make(places) returns inputs, weights, targets, results of the fit and those of the
    rounded weights. U'U = inv(A). total: sum of the weights, with those of the prior. weight: without. Yields places and
    results."""
    count = torch.unique_consecutive(text, return_counts=True)[1]
    start, order = count.cumsum(0) - count, count.argsort()
    sizes, a = count[order].tolist(), 0
    while a < len(sizes):
        b = a + 1
        while b < len(sizes) and (b + 1 - a) * sizes[b] <= most:
            b += 1
        c, pick = sizes[b - 1], order[a:b]
        steps = torch.arange(c, device=dev)
        here = steps < count[pick, None]
        at = (start[pick, None] + steps)[here]
        x, w, y, fitted, got = make(at)
        root = w.sqrt()[:, None]

        def pad(v):
            o = torch.zeros(b - a, c, v.shape[1], device=dev)
            o[here] = v
            return o

        v = pad(torch.cat([(x - mean) @ U.T * (root / total**.5), root / weight**.5], 1))
        if os.environ.get('DEBUG'):
            top = torch.linalg.eigvalsh(v.double() @ v.double().transpose(1, 2))[:, -1]
            if top.max() > .97:
                j = top.argmax()
                log(f'texts of {c}: largest eigenvalue {top[j].item():.5f}, trace {v[j].square().sum().item():.3f}, samples '
                    f'{count[pick[j]].item()}, of the mean {v[j, :, -1].square().sum().item():.5f}, largest sample '
                    f'{v[j].square().sum(1).max().item():.5f}')
        K, info = torch.linalg.cholesky_ex(torch.eye(c, device=dev) - .98 * v @ v.transpose(1, 2))
        K[info > 0] = torch.eye(c, device=dev)
        K = torch.cholesky_inverse(K)
        t = K.diagonal(dim1=1, dim2=2).sum(1) - c
        size = (t / (K.square().sum((1, 2)) - t - c).clamp(min=1e-9)).clamp(0, 1).sqrt()
        left = K @ (pad(root * (y - fitted)) + size[:, None, None] * pad(root * (fitted - got)))
        yield at, y - left[here] / root
        a = b


CODES = True


def codes(x):
    """8-bit numbers with one range per row."""
    low, high = x.amin(-1, keepdim=True).clamp(max=0), x.amax(-1, keepdim=True).clamp(min=0)
    unit = (high - low) / 255 + 1e-30
    zero = (-low / unit).round()
    return (((x / unit).round() + zero).clamp(0, 255) - zero) * unit


class Matrix:
    """A rounded matrix or, for experts, a stack of them: weights are q/4 * a[input] * c[output], plus b."""

    def __init__(self, W, U, a, c, lam, fixed=False):
        """fixed: the scales of the inputs have to stay as they are."""
        large = W.abs()
        if fixed:
            c = torch.maximum(c, (large / a[:, :, None]).amax(1) / 3800)
        else:
            a = torch.maximum(a, (large / c[:, None]).amax(2) / 3800)
        del large
        self.a = a  # [1 or E, k]
        self.c = c  # [E, n]
        self.q, self.kind = rounded(W, U, a, c, lam)
        self.bits = size(self.kind, W.shape[2])

    def scale(self, e):
        return self.a[e if len(self.a) > 1 else 0]

    def w(self, e=0):
        return self.q[e].float() * (.25 * self.scale(e))[:, None] * self.c[e]

    @careful
    def center(self, x, y, zero=None):
        """x, y: means of the inputs and of the targets, [E, ..]. zero: what is taken away from the inputs."""
        self.zero = x if zero is None else zero.expand_as(x)
        self.b = torch.stack([y[e] - (x[e] - self.zero[e]) @ self.w(e) for e in range(len(self.q))])
        return self

    def __call__(self, x, e=0):
        x = (x - self.zero[e]) * self.scale(e)
        if CODES:
            x = codes(x)
        return x @ (self.q[e].float() * .25 * self.c[e]) + self.b[e]

    def parts(self, e=0, unit=1.):
        """For the file: numbers, kinds, scales and biases of the columns, in units of the outputs."""
        f = lambda x: x.cpu().numpy()
        return f(self.q[e]), f(self.kind[e]), f(.25 * self.c[e] * unit), f(self.b[e] * unit)

    def saved(self):
        """For the tuning: the numbers, the scales of the columns, and the rest."""
        kind = torch.int8 if max(q.abs().max().item() for q in self.q) < 128 else torch.int16
        q = torch.stack([q.to(kind).cpu() for q in self.q])
        return dict(q=q, c=self.c.cpu(), a=self.a.cpu(), zero=self.zero.cpu(), b=self.b.cpu())


class Report:
    def __init__(self):
        self.sums = {}

    def add(self, part, bits, weights):
        a = self.sums.setdefault(part, [0., 0])
        a[0] += float(bits)
        a[1] += weights

    def __str__(self):
        return ' '.join(f'{p} {a / b:.2f}' for p, (a, b) in self.sums.items())

    def total(self):
        return [sum(v[i] for p, v in self.sums.items() if '*' not in p) for i in (0, 1)]


class Table:
    """A token table W [tokens, D], rounded. C: second moments of what it is multiplied with, or of the gradient behind
    it. Tokens with a similar need for bits share a block."""

    def __init__(self, W, C, importance, o):
        n = len(W)
        assert n % 32 == 0
        U = factor(C[None].clone(), o.damp)[0]
        d = U[0].diagonal()
        self.order = ((W.square() / d.square()).sum(1) * importance).argsort()
        self.c = (.5 / importance.sqrt())[self.order]
        V = W[self.order].T.contiguous()
        # the sum of 8-bit inputs times weights has to stay below 2^31
        self.c = torch.maximum(self.c, (V.abs() / (o.table * d)[:, None]).sum(0) * (4 * 255 / 2**31 / .95))
        self.a = torch.maximum(o.table * d, (V.abs() / self.c).amax(1) / 3800)
        self.q, self.kind = rounded(V[None], U, self.a[None], self.c[None], o.lam)
        self.bits = size(self.kind, n).item()

    def table(self):
        """As it will be read [tokens, D]."""
        out = torch.empty(self.q.shape[2], self.q.shape[1], device=dev)
        out[self.order] = (self.q[0].float() * (.25 * self.a)[:, None] * self.c).T
        return out

    def parts(self):
        f = lambda x: x.cpu().numpy()
        return f(self.q[0]), f(self.kind[0]), f(.25 * self.c), f(self.order)


def tuned(b, up, change):
    """An expert (see large.expert) with other scales and biases for its columns."""
    if change is None:
        return b
    from zerodram.convert import halves
    b, w = np.frombuffer(b, 'u1').copy(), len(up)
    h, D = w // 2, len(change[2])
    head, first = b[:16].view('<f4'), 16 + 2 * h
    places = b[first:first + (w + D) // 32 * 4].view('<u4').astype('i8') * 16 - 128
    sides = b[places[:, None] + np.arange(128)].view('<f2').reshape(-1, 2, 32).astype('f4')
    for j, (s, c, add) in enumerate(((slice(0, w // 32), change[0], change[1] * up),
                                     (slice(w // 32, None), change[2], change[3]))):
        scale, unit = halves((sides[s, 0] * head[j]).ravel() * c)
        bias, base = halves((sides[s, 1] * head[2 + j]).ravel() + add)
        head[j], head[2 + j] = unit, base
        new = np.stack([scale.reshape(-1, 32), bias.reshape(-1, 32)], 1).astype('<f2')
        b[places[s, None] + np.arange(128)] = np.ascontiguousarray(new).view('u1').reshape(-1, 128)
    return b.tobytes()


class Output:
    """Keeps the compressed layers on the disk until all of them can be put into one file."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.pool = concurrent.futures.ThreadPoolExecutor(os.cpu_count())
        self.writer = concurrent.futures.ThreadPoolExecutor(1)
        self.last = self.writer.submit(lambda: None)

    def layer(self, *a):
        """Goes on in the background."""
        self.last.result()
        self.last = self.writer.submit(self.write, *a)

    def write(self, i, record, experts):
        """experts: arguments of large.expert."""
        from zerodram.large import expert
        with open(f'{self.folder}/{i}.pickle', 'wb') as f:
            pickle.dump(record, f, 4)
        if not experts:
            return
        sizes = []
        with open(f'{self.folder}/{i}.experts', 'wb') as f:
            for b in self.pool.map(lambda x: expert(*x), experts):
                f.write(b)
                sizes.append(len(b))
        np.save(f'{self.folder}/{i}.npy', np.array(sizes))

    def join(self, o):
        """Writes the file. o.tuned: what tune.py has found."""
        from zerodram.large import write_large
        from zerodram.text import from_json
        start, m = time.time(), pickle.load(open(f'{self.folder}/whole.pickle', 'rb'))
        count = len([x for x in os.listdir(self.folder) if x.endswith('.pickle')]) - 1
        layers = m['layers'] = [pickle.load(open(f'{self.folder}/{i}.pickle', 'rb')) for i in range(count)]
        new = {k: v.numpy() for k, v in torch.load(o.tuned).items()} if o.tuned else None
        if new:
            m['norm'], m['input'] = m['norm'] * new['last'], m['input'] * new['input']
            m['note']['tuned'], m['share'] = True, float(new.get('share', m.get('share', 0)))
            for i, l in enumerate(layers):
                g = lambda k: new[f'{i}.{k}']
                for a, b in dict(n1='n1', n2='n2', ao='ao', nq='qn', nk='kn').items():
                    l[a] = l[a] * g(b)
                # the units of the biases of every matrix
                units = [('A', l['unit']), ('O', 1.)] + ([('R', 1.)] if m['top'] else [('M', l['up'][0]), ('D', 1.)])
                l['m'] = [(w, kind, scale * g(k + '.c')[0], bias + g(k + '.b')[0] * unit)
                          for (w, kind, scale, bias), (k, unit) in zip(l['m'], units)]

        def experts():
            for i, l in enumerate(layers):
                with open(f'{self.folder}/{i}.experts', 'rb') as f:
                    jobs = []
                    for e, n in enumerate(np.load(f'{self.folder}/{i}.npy')):
                        change = [new[f'{i}.{k}'][e] for k in ('M.c', 'M.b', 'D.c', 'D.b')] if new else None
                        jobs.append(self.pool.submit(tuned, f.read(n), l['up'][e], change))
                yield from (j.result() for j in jobs)

        n = write_large(o.out, m, experts() if m['top'] else (), o.positions, from_json(f'{o.model}/tokenizer.json'),
                        m['note'], os.cpu_count())
        log(f'{o.out}: {n / 1e9:.3f} GB, {time.time() - start:.0f} s')


def compress(files, S, train, test, names, o):
    c = files.config
    T, count = train.shape[1], o.layers or c['num_hidden_layers']
    net, E = Net(c, T), max(c.get('num_experts', 0), 1)
    net.share = o.share
    S = Statistics(S, net, o.plain)
    ids = torch.as_tensor(np.concatenate([train, test]), device=dev).long()
    N, Nt = ids.numel(), train.size
    assert len(train) % 16 == 0
    out = Output(o.parts) if o.out else None
    kept, saver = None, concurrent.futures.ThreadPoolExecutor(1)  # for the tuning: a file for every layer
    saving = saver.submit(lambda: None)
    if o.tune:
        os.makedirs(o.tune, exist_ok=True)
    rate, start, step = Report(), time.time(), o.step
    table, tied = files('model.embed_tokens.weight').float()[:, S.resid], 'lm_head.weight' not in files
    small = torch.bfloat16 if o.half else torch.float32
    X = table[ids.flatten()].to(small)  # teacher X, student Y
    head, last = last_product(files)
    head, last = head[:, S.resid], last[S.resid]
    likely = S.S['p'].to(dev).clamp(min=0) + o.floor
    first = Table(table, S.whole('emb') + S.whole('head') if tied else S.whole('emb'), likely, o)
    rate.add('t', first.bits, table.numel())
    embedding = first.table()
    Y = embedding[ids.flatten()].to(small)
    embedding = embedding.bfloat16().cpu() if o.tune else None
    second = first
    if not tied:
        second = Table(head, S.whole('head'), likely, o)
        rate.add('h', second.bits, table.numel())
    log(f'token tables: {rate}')
    ends = (head.cpu(), last), (second.table().cpu(), last)
    if out:
        f = lambda x: x.cpu().numpy()
        whole = dict(kv=net.G, heads=net.H, head=net.HD, hidden=0, theta=net.theta, eps=net.eps,
                     top=net.top if net.E else 0, count=net.E, share=o.share if net.E else 0, norm=f(last * second.a), input=f(first.a),
                     table=second.parts(), first=None if tied else first.parts())
    del table, head, first, second
    bits, loss = widths(S, count, o.cache)
    log(f'cache: {bits.float().mean().item():.2f} bits, expected divergence {loss:.4f}')
    CH, PART = chunks(Nt, 16 * T) + [slice(Nt + t.start, Nt + t.stop) for t in chunks(N - Nt, 16 * T)], 1 << 15
    unit = lambda imp: .5 / imp.sqrt()

    for i, L in Loader(files, net, range(count)):
        tick = time.time()
        torch.cuda.reset_peak_memory_stats()
        s = S.layer(i)
        L.reorder(net, S.resid, s['value'], s['hidden'])
        width = bits[i]

        def norm(x, n):
            x = x.float()
            return x / net.rms(x) * n

        def product(part, m, W0, imp):
            xx, xy, mx, my = m.moments()
            W, U, V = fit(xx[None], xy[None], W0[None], o.damp, o.pull if part == 'o' else o.damp)
            p = Matrix(W, U, o.dense * step * U.diagonal(dim1=1, dim2=2), unit(imp)[None], o.lam)
            rate.add(part, p.bits.sum(), W0.numel())
            p.center(mx[None], my[None])
            return p, whole_texts(W[0], V[0], p, mx, my, m.w)

        def whole_texts(W, V, p, mx, my, weight):
            """The function of a rounded matrix for whole texts: with --apart, sample texts get what a fit without them
            gives."""
            def run(t, x, make):
                if not o.apart or t.start >= Nt:
                    return p(x)
                y, w = make()
                pick = lambda at: (x[at], w[at], y[at], (x[at] - mx) @ W + my, p(x[at]))
                out = torch.empty_like(y)
                for at, v in apart(torch.arange(len(x), device=dev) // T, pick, mx, V, weight, weight):
                    out[at] = v
                if t.start == 0 and os.environ.get('DEBUG'):
                    show('matrix', y, w, p(x), out)
                return out
            return run

        def attention(y):
            """The student's: its keys and values come from the compressed cache."""
            q, k, v = net.split(y, L)
            if CODES:
                k, v = (cached(x, u, width[:, j]) for j, (x, u) in enumerate(zip((k, v), s['shape'])))
            return net.attend(q, k, v)

        # queries, keys, values
        m = Sums(*L.A.shape)
        for t in CH:
            if t.start < Nt:
                m.add(norm(Y[t], L.n1), norm(X[t], L.n1) @ L.A)
        fa, run = product('a', m, L.A, fisher(s['ga']))
        # the output of the attention: towards the residual stream of the teacher
        assert o.correct == 1 or not o.apart
        m, seen, typical = Sums(*L.O.shape), [], []
        for t in CH:
            x, y = X[t].float(), Y[t].float()
            kv = norm(x, L.n1) @ L.A
            hx = net.attention(kv, L) @ L.O
            hy = attention(run(t, norm(y, L.n1), lambda: (kv, torch.ones(len(kv), device=dev))))
            X[t] = (x + hx).to(small)
            seen.append(hy.to(small))
            if t.start < Nt:
                r = (x + hx).square().mean(1)
                typical.append(r.mean())
                m.add(hy, hx + o.correct * (x - y), r.mean() / r)
        fo, run = product('o', m, L.O, fisher(s['go']))
        for t in CH:
            x = X[t].float()
            want = lambda: (x - Y[t].float(), typical.pop(0) / x.square().mean(1))
            Y[t] = (Y[t].float() + run(t, seen.pop(0).float(), want)).to(small)
        if out:
            unit_k, unit_v = (x / 127 for x in s['shape'])
            ones = torch.ones((net.H + net.G) * net.HD, device=dev)
            shares = unit_v.repeat_interleave(net.H // net.G, 0).flatten()
            record = dict(m=[fa.parts(unit=torch.cat([ones, 1 / unit_v.flatten()])), fo.parts()],
                          n1=f(L.n1 * fa.a[0]), z1=f(fa.zero[0] * fa.a[0]), ao=f(fo.a[0] * shares),
                          zo=f(fo.zero[0] * fo.a[0]), nq=f(L.qn * unit_k), nk=f(L.kn / unit_k),
                          cache=f(width.view(net.G, -1, 16)), unit=f(torch.cat([ones, 1 / unit_v.flatten()])))
        if o.tune:
            kept = dict(A=fa.saved(), O=fo.saved(), qn=L.qn.cpu(), kn=L.kn.cpu(), n1=L.n1.cpu(), n2=L.n2.cpu(),
                        bits=width.cpu(), shape=[x.cpu() for x in s['shape']])
        del m, fa, fo
        # what the experts receive
        rx, ry = (torch.cat([net.rms(x[t].float()) for t in CH]) for x in (X, Y))
        zx = lambda t: X[t].float() / rx[t] * L.n2
        zy = lambda t: Y[t].float() / ry[t] * L.n2
        m = Sums(net.D, 1)
        for t in CH:
            if t.start < Nt:
                z = zy(t)
                m.add(z, z[:, :1])
        base, _, mean, _ = m.moments()
        common = step * factor(base[None].clone(), o.damp)[0].diagonal(dim1=1, dim2=2)  # scales for all experts
        if L.R is not None:
            m = Sums(*L.R.shape)
            for t in CH:
                if t.start < Nt:
                    m.add(zy(t), zx(t) @ L.R)
            xx, xy, mx, my = m.moments()
            W, U, V = fit(xx[None], xy[None], L.R[None], o.damp, o.damp)
            fr = Matrix(W, U, common, o.router * unit(fisher(s['gr']))[None], o.lam, True).center(mx[None], my[None])
            rate.add('r', fr.bits.sum(), L.R.numel())
            run = whole_texts(W[0], V[0], fr, mx, my, m.w)
            ones = lambda t: torch.ones(t.stop - t.start, device=dev)
            idx, share = net.student(torch.cat([run(t, zy(t), lambda: (zx(t) @ L.R, ones(t))) for t in CH]))
            asked = (share > 0).float().sum(1).mean().item()
            ix, sx = net.route(torch.cat([zx(t) @ L.R for t in CH]))
            agree = (idx[Nt:, :, None] == ix[Nt:, None]).any(2).float().mean().item()
        else:
            idx, share = net.routes(ry, L)
            ix, sx, agree, asked = idx, share, 1., 1.
        rows, trows = groups(idx, E), groups(ix, E)
        uses = torch.tensor([(r < Nt).sum().item() for r, _ in rows], device=dev).float()
        # importance of the columns: given that the expert is used, times how often that is
        h, w = L.D.shape[1], L.M.shape[2]
        ns, power = s['uses'], s['power']
        gm = s['gm'] * S.S['N']
        x = gm.view(E, -1, 2, 16)
        typical = (x.sum((0, 1, 3)) / ns.sum() / h)[None, :, None].expand(h // 16, 2, 16).flatten()
        often = (uses / Nt).clamp(min=1 / Nt)
        if L.R is not None:
            often = often**o.usage * (net.top / E)**(1 - o.usage)
        cm = unit(fisher((gm + 64 * typical) / (ns[:, None] + 64)) * often[:, None])
        per = torch.where(ns > 0, power / ns.clamp(min=1), power.sum() / ns.sum())
        cd = unit(fisher(s['gd'].sum(0) / power.sum() * S.S['N']) * (per * often)[:, None])
        del gm, x
        # one pass over the experts of the teacher: outputs, and what is left when the student's routes are used
        want, left = torch.zeros_like(X), Y.neg()
        for e in range(E):
            M, D = L.m(e), L.d(e)
            for (row, slot), part, to in (rows[e], -share, left), (trows[e], sx, want):
                for t in chunks(len(row), PART):
                    r = row[t]
                    to.index_add_(0, r, (gated(zx(r) @ M) @ D * part[r, slot[t], None]).to(small))
        for t in CH:
            left[t] = ((left[t].float() + X[t] + want[t]) * o.correct / share[t].square().sum(1, keepdim=True)).to(small)
        if o.tune:
            kept['M'], kept['D'] = [], []
            if L.R is not None:
                kept['R'] = fr.saved()
        got_, middle, mb, db, blobs, ups = torch.zeros_like(Y), rx.square().mean(), [], [], [], []
        for part in chunks(E, o.group):
            # the gates
            got, totals = [], []
            for e in range(part.start, part.stop):
                M, (row, slot) = L.m(e), rows[e]
                m = Sums(net.D, w)
                for t in chunks(len(row), PART):
                    r, g = row[t], share[row[t], slot[t]]
                    k = r < Nt
                    m.add(zy(r[k]), zx(r[k]) @ M, g[k].square())
                a, b, mu, my = m.moments()
                ne = m.w**2 / max(m.w2, 1e-30)
                n0 = o.prior + o.broad * ne if L.R is not None else 0  # as if n0 more usual tokens agreed with the teacher
                a, b = (ne * a + n0 * base) / (ne + n0), (ne * b + n0 * base @ M) / (ne + n0)
                if ne < 1:
                    mu, my = mean, mean @ M
                got.append((a, b, mu, my))
                totals.append((m.w * (ne + n0) / max(ne, 1e-30), m.w))
            xx, xy, mx, my = [torch.stack(v) for v in zip(*got)]
            W, U, V = fit(xx, xy, L.M[part].float(), o.damp, max(o.damp, o.hold))
            mm = Matrix(W, U, common, cm[part], o.lam, True).center(mx, my, mean[None])
            mb.append(mm.bits)
            if o.tune:
                kept['M'].append(mm.saved())
            # the outputs: towards the teacher's expert and a share of the error that is left
            got, hs, totals2 = [], [], []
            for e in range(part.start, part.stop):
                M, D, (row, slot), j = L.m(e), L.d(e), rows[e], e - part.start
                known = int((row < Nt).sum())
                hidden = torch.empty(len(row), h, device=dev)
                for t in chunks(len(row), PART):
                    if t.stop > known or not o.apart:
                        hidden[t] = gated(mm(zy(row[t]), j))
                if o.apart and known:
                    def make(at):
                        r = row[at]
                        z = zy(r)
                        return z, share[r, slot[at]].square(), zx(r) @ M, (z - mx[j]) @ W[j] + my[j], mm(z, j)
                    for at, v in apart(row[:known] // T, make, mx[j], V[j], *totals[j]):
                        hidden[at] = gated(v)
                        if e < 3 and os.environ.get('DEBUG'):
                            _, q, y, _, plain = make(at)
                            show(f'gates {e}', y, q, plain, v)
                hs.append(hidden)
                m = Sums(h, h + net.D)
                for t in chunks(known, PART):
                    r, g = row[t], share[row[t], slot[t]]
                    m.add(hidden[t], torch.cat([gated(zx(r) @ M), left[r] * g[:, None]], 1),
                          g.square() / rx[r, 0].square() * middle)
                a, b, mu, nu = m.moments()
                b, nu = b[:, :h] @ D + b[:, h:], nu[:h] @ D + nu[h:]
                ne = m.w**2 / max(m.w2, 1e-30)
                n0 = (o.prior + o.broad * ne) / 4 if L.R is not None else 0
                dia = torch.diag(s['hid'][e] + 1e-12)
                got.append(((ne * a + n0 * dia) / (ne + n0), (ne * b + n0 * dia @ D) / (ne + n0), mu, nu))
                totals2.append((m.w * (ne + n0) / max(ne, 1e-30), m.w))
            del W, U, V, xx, xy
            xx, xy, mx, my = [torch.stack(v) for v in zip(*got)]
            W, U, V = fit(xx, xy, L.D[part].float(), o.damp, o.pull)
            p = Matrix(W, U, step * U.diagonal(dim1=1, dim2=2), cd[part], o.lam).center(mx, my)
            db.append(p.bits)
            if o.tune:
                kept['D'].append(p.saved())
            for e in range(part.start, part.stop):
                M, D, (row, slot), j = L.m(e), L.d(e), rows[e], e - part.start
                known, hidden = int((row < Nt).sum()), hs[j]
                for t in chunks(len(row), PART):
                    t = slice(max(t.start, known), t.stop) if o.apart else t
                    if t.stop > t.start:
                        r = row[t]
                        got_.index_add_(0, r, (p(hidden[t], j) * share[r, slot[t], None]).to(small))
                if o.apart and known:
                    def make(at):
                        r, v = row[at], hidden[at]
                        g = share[r, slot[at]]
                        return (v, g.square() / rx[r, 0].square() * middle, gated(zx(r) @ M) @ D + left[r] * g[:, None],
                                (v - mx[j]) @ W[j] + my[j], p(v, j))
                    for at, v in apart(row[:known] // T, make, mx[j], V[j], *totals2[j]):
                        if e < 3 and os.environ.get('DEBUG'):
                            _, q, y, _, plain = make(at)
                            show(f'results {e}', y, q, plain, v)
                        r = row[at]
                        got_.index_add_(0, r, (v * share[r, slot[at], None]).to(small))
                if out:
                    up = torch.ones(w, device=dev).view(-1, 2, 16)
                    up[:, 1] = p.a[j].view(-1, 16)  # the scales of the hidden units go into one of their two factors
                    ups.append(f(up.flatten()))
                    blobs.append((mm.parts(j, up.flatten()), p.parts(j), f(p.zero[j] * p.a[j])))
            del W, U, V, xx, xy, p, hs
        x = torch.cat(mb)
        rate.add('m', x.sum(), L.M.numel())
        rate.add('m*', (x * uses).sum() / uses.sum(), net.D * w)
        x = torch.cat(db)
        rate.add('d', x.sum(), L.D.numel())
        rate.add('d*', (x * uses).sum() / uses.sum(), h * net.D)
        for t in CH:
            X[t] = (X[t].float() + want[t]).to(small)
            Y[t] = (Y[t].float() + got_[t]).to(small)
        if out:
            whole['hidden'] = h
            record.update(n2=f(L.n2 * common[0]), z2=f(mean * common[0]), up=np.stack(ups))
            if L.R is None:
                (gate, down, zd), = blobs
                record['m'] += [gate, down]
                record['zd'] = zd
            else:
                record['m'].append(fr.parts())
            out.layer(i, record, blobs if L.R is not None else ())
        if o.tune:
            saving.result()
            saving = saver.submit(torch.save, kept, f'{o.tune}/{i}.pt')
            kept = None
        del want, got_, left, rows, trows, base, blobs
        if i % o.every == 0 or i + 1 == count:
            d = torch.cat([(Y[t].float() - X[t].float()).square().sum(1) / X[t].float().square().sum(1) for t in CH])
            d = d.view(-1, T).mean(1)
            d, new = d[:len(train)], d[len(train):]
            asks = torch.tensor([x == 'mmlu' for x in names], device=dev)
            log(f'layer {i}: {rate} | error {d.mean():.4f} new text {new[~asks].mean():.4f} exam '
                f'{new[asks].mean():.4f} same experts {agree:.3f} | '
                f'{asked:.2f} per token | {time.time() - tick:.1f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    bits, weights = rate.total()
    log(f'{bits / 8e9:.3f} GB for {weights / 1e9:.2f} G weights: {bits / weights:.3f} bits, {time.time() - start:.0f} s')
    if count == c['num_hidden_layers']:
        both = [[x.to(dev) for x in h] for h in ends]
        compare(*both, net, X[Nt:], Y[Nt:], ids.flatten()[Nt:], names)
        if o.keep:
            torch.save(dict(states=Y[Nt:].float().cpu(), want=X[Nt:].float().cpu(), resid=S.resid.cpu(), test=test,
                            names=names), o.keep)
        if o.tune:
            # Texts for the tuning: those that the compression has not seen, but the statistics.
            fresh, want = S.S['ids'], S.S['want'][:, S.resid.cpu()]
            if o.old:
                fresh, want = torch.cat([ids[:len(train)].cpu(), fresh]), torch.cat([X[:Nt].bfloat16().cpu(), want])
            state = dict(share=o.share, layers=count, first=embedding, ends=ends, ids=torch.cat([fresh, ids[len(train):].cpu()]),
                         want=torch.cat([want, X[Nt:].bfloat16().cpu()]), Nt=fresh.numel(), names=names,
                         resid=S.resid.cpu())
            del X, Y
            saving.result()
            torch.save(state, f'{o.tune}/rest.pt')
            log(f'{o.tune}: {sum(e.stat().st_size for e in os.scandir(o.tune)) / 1e9:.2f} GB')
    if out:
        options = {k: v for k, v in vars(o).items() if k in ('step', 'table', 'damp', 'pull', 'rows', 'cache', 'prior')}
        whole['note'] = dict(model=o.name or os.path.basename(o.model), **options)
        pickle.dump(whole, open(f'{o.parts}/whole.pickle', 'wb'), 4)
        out.last.result()
        log(f'{o.parts} is complete')
        if o.out != 'later':
            out.join(o)


def last_product(files):
    return (files('lm_head.weight' if 'lm_head.weight' in files else 'model.embed_tokens.weight').float(),
            files('model.norm.weight').float())


EXAM = 16141, 25, (362, 425, 356, 422)  # "Answer", ":", " A" to " D" for the tokenizer of Qwen


@careful
def compare(first, second, net, X, Y, ids, names):
    """Distance between the answers of two networks from their last hidden states. first, second: table and norm."""
    (head, last), (head2, last2), T = first, second, net.T
    sums, right, letters = {}, [], torch.tensor(EXAM[2], device=ids.device)
    for r, name in enumerate(names):
        s = slice(r * T, (r + 1) * T)
        p = (X[s] / net.rms(X[s]) * last @ head.T).log_softmax(-1)
        q = (Y[s] / net.rms(Y[s]) * last2 @ head2.T).log_softmax(-1)
        want = ids[s][1:, None]
        v = [(p.exp() * (p - q)).sum(-1).mean(), -p[:-1].gather(1, want).mean(), -q[:-1].gather(1, want).mean(),
             (p.argmax(-1) == q.argmax(-1)).float().mean()]
        sums.setdefault(name, []).append([float(x) for x in v])
        if name == 'mmlu':
            t = ids[s]
            at = 1 + ((t[:-2] == EXAM[0]) & (t[1:-1] == EXAM[1]) & torch.isin(t[2:], letters)).nonzero()[:, 0]
            right += [[(letters[x[i, letters].argmax()] == t[i + 1]).item() for x in (p, q)] for i in at.tolist()]
    sums['all'] = [x for n, v in sums.items() if n != 'mmlu' for x in v]
    for name, v in sums.items():
        kl, a, b, same = np.mean(v, 0)
        log(f'  {name:6s} KL {kl:.4f}  loss {a:.4f} -> {b:.4f}  same first choice {same:.3f}')
    if right:
        a, b = np.mean(right, 0)
        log(f'  mmlu   right answers {a:.3f} -> {b:.3f} of {len(right)} questions')


def evaluate(files, other, test, names):
    """Runs the original and other weights over the test texts."""
    c, T = files.config, test.shape[1]
    net, n, start = Net(c, T), c['num_hidden_layers'], time.time()
    ids = torch.as_tensor(test, device=dev).long()
    X, Y = (f('model.embed_tokens.weight', 'cpu')[ids.flatten().cpu()].to(dev).float() for f in (files, other))
    for (i, L), (_, K) in zip(Loader(files, net, range(n)), Loader(other, net, range(n))):
        if i % 12 == 0:
            log(f'layer {i}')
        for Z, W in ((X, L), (Y, K)):
            for s in chunks(len(Z), 8 * T):
                Z[s] = layer(net, W, Z[s])
    log(f'{time.time() - start:.0f} s')
    compare(last_product(files), last_product(other), net, X, Y, ids.flatten(), names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['stats', 'run', 'test', 'gguf', 'join'])
    p.add_argument('model')
    p.add_argument('--data', default='/content/tokens.npz')
    p.add_argument('--stats', default='/content/stats.pt')
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--layers', type=int, default=0)
    p.add_argument('--step', type=float, default=1e-4)
    p.add_argument('--dense', type=float, default=1., help='times the step: for the weights that every token needs')
    p.add_argument('--share', type=float, default=0., help='experts with a smaller share are left out')
    p.add_argument('--lam', type=float, default=.5)
    p.add_argument('--damp', type=float, default=.01)
    p.add_argument('--pull', type=float, default=.01)
    p.add_argument('--tests', type=int, default=8)
    p.add_argument('--exam', type=int, default=96, help='rows of questions with four answers, if the data has them')
    p.add_argument('--prior', type=float, default=1024)
    p.add_argument('--broad', type=float, default=0, help='the prior is at least this share of the tokens of an expert')
    p.add_argument('--apart', action='store_true', help='sample texts get the results of fits that have not seen them')
    p.add_argument('--hold', type=float, default=0, help='pull of the gates of the experts to those of the original')
    p.add_argument('--usage', type=float, default=1)
    p.add_argument('--router', type=float, default=.125)
    p.add_argument('--correct', type=float, default=1)
    p.add_argument('--group', type=int, default=16)
    p.add_argument('--every', type=int, default=4)
    p.add_argument('--gguf', default='')
    p.add_argument('--table', type=float, default=1.8e-4)
    p.add_argument('--floor', type=float, default=1e-5)
    p.add_argument('--exact', action='store_true', help='without 8-bit inputs and without the compressed cache')
    p.add_argument('--plain', action='store_true', help='keep the order of the dimensions')
    p.add_argument('--cache', type=float, default=5.25, help='bits per number of the cache')
    p.add_argument('--more', type=int, default=0, help='stats: rows for the tuning, before those of the statistics')
    p.add_argument('--out', default='', help='write the file, or only its parts: later')
    p.add_argument('--parts', default='/content/parts', help='folder for finished layers')
    p.add_argument('--positions', type=int, default=32768)
    p.add_argument('--name', default='')
    p.add_argument('--tune', default='', help='folder for what tune.py needs')
    p.add_argument('--keep', default='', help='save the last states of the test texts')
    p.add_argument('--tuned', default='', help='what tune.py has found, for join')
    p.add_argument('--old', action='store_true', help='tune with the texts of the compression, too')
    p.add_argument('--half', action='store_true', help='keep the states of all tokens in 16 bits')
    p.add_argument('--fast', action='store_true', help='products of numbers with 11 bits for states and sums')
    o = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = o.fast
    if o.what == 'test':
        return test_round()
    if o.what == 'join':
        return Output(o.parts).join(o)
    files, data = Files(o.model), np.load(o.data)
    if o.what == 'stats':
        rows = data['train'][:, :o.length]
        statistics(files, rows[-o.rows:], o.stats, o.layers, rows[-o.rows - o.more:-o.rows])
        return
    pick = [i for i, x in enumerate(data['names']) if list(data['names'][:i]).count(x) < (o.exam if x == 'mmlu' else o.tests)]
    if o.what == 'gguf':
        g = Gguf(o.gguf.split(','), files.config)
        log(f'{o.gguf}: {g.size() / 1e9:.2f} GB')
        evaluate(files, g, data['test'][pick, :o.length], data['names'][pick])
    else:
        global CODES
        CODES = not o.exact
        S = torch.load(o.stats, mmap=True)
        log(' '.join(f'{k}={v}' for k, v in vars(o).items()))
        compress(files, S, data['train'][:o.rows, :o.length], data['test'][pick, :o.length], data['names'][pick], o)


def test_round():
    """The kernel against the numbers of the simulation: Gaussian weights without correlation."""
    g = torch.Generator(dev).manual_seed(1)
    E, k, n = 4, 256, 512
    U = torch.eye(k, device=dev).expand(E, k, k).contiguous()
    for sg in (.8, 1.2, 2.07, 2.9, 3.5, 5.8):
        W = torch.randn(E, k, n, device=dev, generator=g) * sg
        a, c = torch.ones(E, k, device=dev), torch.ones(E, n, device=dev)
        q, kind = rounded(W.clone(), U, a, c, .5, 0)
        D = (q.float() / 4 - W).square().mean().item() / sg**2
        b = (kind & 15).float()
        R = (b - 1).clamp(min=0).mean().item()
        # the trellis
        v = q.view(-1, 32).long()
        v = v[(v != 0).any(1)]
        s3 = (v % 3 == 0).all(1)
        y = torch.where(s3[:, None], v // 3 - 1, v // 2 - 1) // 2
        o = torch.tensor([4 * (i % 8) + i // 8 for i in range(32)], device=dev)
        y = y[:, o]
        Q, P = y & 1, y >> 1 & 1
        bad = (P != (Q.roll(1, 1) ^ Q.roll(-2, 1) ^ Q.roll(-3, 1))).any(1).float().mean().item()
        print(f'std {sg}: rate {R:.3f} error {-10 * math.log10(D):.2f} dB, gap {R + math.log2(D) / 2:.3f} bit, '
              f'step 1.5 in {(kind >> 4).float().mean().item():.2f}, wrong parities {bad:.4f}')
    W = torch.randn(128, 2048, 1536, device=dev)
    U = torch.eye(2048, device=dev).expand(128, 2048, 2048).contiguous()
    torch.cuda.synchronize()
    t = time.time()
    rounded(W, U, torch.full((128, 2048), .4, device=dev), torch.ones(128, 1536, device=dev))
    torch.cuda.synchronize()
    print(f'128 matrices of 2048 x 1536: {time.time() - t:.2f} s')


if __name__ == '__main__':
    main()
