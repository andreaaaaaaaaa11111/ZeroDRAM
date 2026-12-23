"""Compresses Qwen3 models (dense and mixture of experts) layer by layer on a GPU and measures the result."""
import argparse
import concurrent.futures
import ctypes
import json
import math
import os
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


class Layer:
    """Matrices are [inputs, outputs]. A: queries, keys, values. M [E, D, 2h]: gate and up. D [E, h, D]."""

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

    def cuda(self):
        for k in ('A', 'O', 'R', 'qn', 'kn', 'n1', 'n2'):
            v = getattr(self, k)
            setattr(self, k, None if v is None else v.to(dev).float())
        self.M, self.D = self.M.to(dev).transpose(1, 2).contiguous(), self.D.to(dev).transpose(1, 2).contiguous()
        return self

    def m(self, e):
        return self.M[e].float()

    def d(self, e):
        return self.D[e].float()


class Loader:
    """Layers in some order, the next one is read ahead."""

    def __init__(self, files, order):
        self.files, self.order = files, list(order)
        self.pool = concurrent.futures.ThreadPoolExecutor(1)

    def __iter__(self):
        wait = self.pool.submit(Layer, self.files, self.order[0])
        for k, i in enumerate(self.order):
            layer = wait.result().cuda()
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
        turn = torch.arange(T, device=dev)[:, None] / float(c['rope_theta'] if 'rope_theta' in c else c['rope_parameters']['rope_theta'])**(torch.arange(0, self.HD, 2, device=dev) / self.HD)
        self.cos, self.sin = turn.cos(), turn.sin()
        self.cut = [self.H * self.HD, self.G * self.HD, self.G * self.HD]

    def rms(self, x):
        return (x.square().mean(-1, keepdim=True) + self.eps).sqrt()

    def turn(self, x):
        u, v = x.chunk(2, -1)
        return torch.cat([u * self.cos - v * self.sin, v * self.cos + u * self.sin], -1)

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

    def routes(self, z, L):
        """Experts [N, top] and their shares."""
        if L.R is None:
            one = torch.zeros(len(z), 1, dtype=torch.long, device=dev)
            return one, torch.ones(len(z), 1, device=dev)
        return self.route(z @ L.R)


def gated(y):
    g, u = y.chunk(2, -1)
    return F.silu(g) * u


def groups(idx, E):
    """For every expert the rows that use it: (rows, slot) as a list."""
    flat = idx.flatten()
    order = flat.argsort(stable=True)
    ends = torch.bincount(flat, minlength=E).cumsum(0).tolist()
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


def chunks(n, size):
    return [slice(a, min(n, a + size)) for a in range(0, n, size)]


# ------------------------------------------------------------------------------------------------------ statistics
def statistics(files, ids, out, layers=None, batch=8):
    """Fisher information of the outputs of all products, moments, routes. ids [rows, T]."""
    c = files.config
    net, count = Net(c, ids.shape[1]), layers or c['num_hidden_layers']
    T, D, E = net.T, net.D, max(net.E, 1)
    ids = torch.as_tensor(ids, device=dev).long()
    N, parts = ids.numel(), chunks(len(ids), batch)
    table = files('model.embed_tokens.weight').float()
    x = [table[ids[p].flatten()].cpu() for p in parts]
    del table
    states = [x]
    S = dict(N=N, recall=[], routes=[])
    level = []
    hint = None
    start = time.time()
    for i, L in Loader(files, range(count)):
        nxt, hit, seen, routes, z1, z2 = [], 0, 0, [], 0, 0
        for b, a in enumerate(states[-1]):
            a = a.to(dev)
            z = a / net.rms(a) * L.n1
            z1 = z1 + z.square().sum(0)
            y = a + net.attention(z @ L.A, L) @ L.O
            z = y / net.rms(y) * L.n2
            z2 = z2 + z.square().sum(0)
            idx, share = net.routes(z, L)
            routes.append(idx.to(torch.uint8).cpu())
            nxt.append((y + mixture(z, L, idx, share)).cpu())
        S['routes'].append(torch.cat(routes))
        S['z1', i], S['z2', i] = z1 / N, z2 / N
        states.append(nxt)
        if i % 8 == 7:
            log(f'forward {i + 1}, {time.time() - start:.0f} s')
    head = files('lm_head.weight' if 'lm_head.weight' in files else 'model.embed_tokens.weight').float()
    last = files('model.norm.weight').float()
    gen = torch.Generator(dev).manual_seed(0)
    grads, spread, second, nll = [], torch.zeros(len(head), device=dev), 0, 0.
    for b, a in enumerate(states.pop()):
        a = a.to(dev)
        r = net.rms(a)
        h = a / r * last
        second = second + h.T @ h
        g = torch.empty_like(h)
        want = torch.cat([ids[parts[b]][:, 1:], ids[parts[b]][:, :1]], 1).flatten()
        for s in chunks(len(h), 2048):
            lp = (h[s] @ head.T).log_softmax(-1)
            nll -= lp.gather(1, want[s, None]).sum().item()
            p = lp.exp()
            spread += (p * (1 - p)).sum(0)
            g[s] = p @ head - head[torch.multinomial(p, 1, generator=gen)[:, 0]]
        t = g * last / r
        grads.append((t - a / (r * r) * (t * a).mean(-1, keepdim=True)).cpu())
    log(f'mean loss of the text {nll / N:.4f}')
    S['p'], S['head'], S['last'] = spread / N, second / N, last
    del head
    for i, L in Loader(files, range(count - 1, -1, -1)):
        zero = lambda *s: torch.zeros(*s, device=dev)
        ga, go, gm, gd, gr = zero(L.A.shape[1]), zero(D), zero(E, L.M.shape[2]), zero(E, D), zero(E)
        uses, power, hid = zero(E), zero(E), zero(E, L.D.shape[1])
        for b, a in enumerate(states.pop()):
            a = a.to(dev).requires_grad_()
            with torch.enable_grad():
                ya = a / net.rms(a) * L.n1 @ L.A
                yo = net.attention(ya, L) @ L.O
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
            want = [a, ya, yo] + ([logits] if logits is not None else []) + inner
            got = torch.autograd.grad(y2, want, gx)
            grads[b] = got[0].cpu()
            ga += got[1].square().sum(0)
            go += got[2].square().sum(0)
            k = 3
            if logits is not None:
                gr += got[3].square().sum(0)
                k = 4
            g2 = gx.square()
            for e, gy in zip(used, got[k:]):
                row, slot = rows[e]
                gm[e] += gy.square().sum(0)
                w = share[row, slot].detach().square()
                gd[e] += w @ g2[row]
                uses[e] += len(row)
                power[e] += w.sum()
            del got, inner, y2, out_
        S['ga', i], S['go', i], S['gm', i], S['gd', i], S['gr', i] = (v / N for v in (ga, go, gm, gd, gr))
        S['uses', i], S['power', i], S['hid', i] = uses, power, hid / uses.clamp(min=1)[:, None]
        if i % 8 == 0:
            log(f'backward {i}, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    S['emb'] = sum(g.to(dev).T @ g.to(dev) for g in grads) / N
    torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in S.items()}, out)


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
    """Weighted second moments of inputs x and targets y."""

    def __init__(self, k, n):
        self.xx, self.xy = torch.zeros(k, k, device=dev), torch.zeros(k, n, device=dev)
        self.x, self.y, self.w, self.w2 = torch.zeros(k, device=dev), torch.zeros(n, device=dev), 0., 0.

    def add(self, x, y, w=None):
        w = torch.ones(len(x), device=dev) if w is None else w
        z = x * w[:, None]
        self.xx.addmm_(z.T, x)
        self.xy.addmm_(z.T, y)
        self.x += z.sum(0)
        self.y += w @ y
        self.w += w.sum().item()
        self.w2 += w.square().sum().item()

    def moments(self):
        w = max(self.w, 1e-30)
        x, y = self.x / w, self.y / w
        return self.xx / w - x[:, None] * x, self.xy / w - x[:, None] * y, x, y


def fit(xx, xy, W0, damp, pull):
    """Least squares towards the targets, with a pull to W0. All [E, ..]. Returns W and U for the rounding."""
    U, s = factor(xx.clone(), pull)
    W = U.transpose(1, 2) @ (U @ (xy + pull * s.square()[:, :, None] * W0))
    return W, U if damp == pull else factor(xx.clone(), damp)[0]


def fisher(g, floor=.1):
    return g + floor * g.mean(-1, keepdim=True)


CODES = True


def codes(x):
    """8-bit numbers with one range per row."""
    low, high = x.amin(1, keepdim=True).clamp(max=0), x.amax(1, keepdim=True).clamp(min=0)
    unit = (high - low) / 255 + 1e-30
    zero = (-low / unit).round()
    return (((x / unit).round() + zero).clamp(0, 255) - zero) * unit


class Matrix:
    """A rounded matrix or, for experts, a stack of them: weights are q/4 * a[input] * c[output], plus b."""

    def __init__(self, W, U, a, c, lam, fixed=False):
        if not fixed:
            a = torch.maximum(a, (W.abs() / c[:, None]).amax(2) / 3800)
        self.a = a  # [1 or E, k]
        self.c = c  # [E, n]
        self.q, self.kind = rounded(W, U, a, c, lam)
        self.bits = size(self.kind, W.shape[2])

    def w(self, e=0):
        return self.q[e].float() * (.25 * self.a[e if len(self.a) > 1 else 0])[:, None] * self.c[e]

    def center(self, x, y, zero=None):
        """x, y: means of the inputs and of the targets, [E, ..]. zero: what is taken away from the inputs."""
        self.zero = x if zero is None else zero.expand_as(x)
        self.b = torch.stack([y[e] - (x[e] - self.zero[e]) @ self.w(e) for e in range(len(self.q))])
        return self

    def __call__(self, x, e=0):
        a = self.a[e if len(self.a) > 1 else 0]
        x = (x - self.zero[e]) * a
        if CODES:
            x = codes(x)
        return x @ (self.q[e].float() * .25 * self.c[e]) + self.b[e]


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


def table_rounded(W, C, importance, o):
    """A token table W [tokens, D]. C: second moments of what it is multiplied with, or of the gradient behind it.
    Tokens with a similar need for bits share a block. Returns the table as it will be read, and its size in bits."""
    n = len(W)
    U = factor(C.to(dev)[None].clone(), o.damp)[0]
    d = U[0].diagonal()
    need = (W.square() / d.square()).sum(1) * importance
    order = need.argsort()
    if n % 32:
        order = torch.cat([order, order[-1:].expand(32 - n % 32)])
    c = (.5 / importance.sqrt())[order]
    V = W[order].T.contiguous()
    a = torch.maximum(o.table * d, (V.abs() / c).amax(1) / 3800)
    q, kind = rounded(V[None], U, a[None], c[None], o.lam)
    out = torch.empty_like(W)
    out[order] = (q[0].float() * (.25 * a)[:, None] * c).T
    return out, size(kind, len(order)).item()


def compress(files, S, train, test, names, o):
    c = files.config
    T, count = train.shape[1], o.layers or c['num_hidden_layers']
    net, E = Net(c, T), max(c.get('num_experts', 0), 1)
    ids = torch.as_tensor(np.concatenate([train, test]), device=dev).long()
    N, Nt = ids.numel(), train.size
    assert len(train) % 16 == 0
    rate, start, step = Report(), time.time(), o.step
    table, tied = files('model.embed_tokens.weight').float(), 'lm_head.weight' not in files
    X = table[ids.flatten()]  # teacher X, student Y
    head = last_product(files)
    likely = S['p'].to(dev).clamp(min=0) + o.floor
    seen, bits = table_rounded(table, S['emb'] + S['head'] if tied else S['emb'], likely, o)
    rate.add('t', bits, table.numel())
    Y = seen[ids.flatten()]
    if not tied:
        seen, bits = table_rounded(head[0], S['head'], likely, o)
        rate.add('h', bits, table.numel())
    log(f'token tables: {rate}')
    ours = seen.cpu(), head[1]
    head = head[0].cpu(), head[1]
    del table, seen
    CH, PART = chunks(N, 16 * T), 1 << 15
    unit = lambda imp: .5 / imp.sqrt()
    stat = lambda *k: S[k].to(dev)

    def product(part, m, W0, imp, st=1.):
        xx, xy, mx, my = m.moments()
        W, U = fit(xx[None], xy[None], W0[None], o.damp, o.pull if part == 'o' else o.damp)
        p = Matrix(W, U, step * st * U.diagonal(dim1=1, dim2=2), unit(imp)[None], o.lam)
        rate.add(part, p.bits.sum(), W0.numel())
        return p.center(mx[None], my[None])

    for i, L in Loader(files, range(count)):
        tick = time.time()
        torch.cuda.reset_peak_memory_stats()
        norm = lambda x, n: x / net.rms(x) * n
        # queries, keys, values
        m = Sums(*L.A.shape)
        for s in CH:
            if s.start < Nt:
                m.add(norm(Y[s], L.n1), norm(X[s], L.n1) @ L.A)
        fa = product('a', m, L.A, fisher(stat('ga', i)))
        # the output of the attention: towards the residual stream of the teacher
        m = Sums(*L.O.shape)
        for s in CH:
            hx = net.attention(norm(X[s], L.n1) @ L.A, L)
            X[s] += hx @ L.O
            if s.start < Nt:
                r = X[s].square().mean(1)
                m.add(net.attention(fa(norm(Y[s], L.n1)), L), hx @ L.O + o.correct * (X[s] - hx @ L.O - Y[s]), r.mean() / r)
        fo = product('o', m, L.O, fisher(stat('go', i)))
        for s in CH:
            Y[s] += fo(net.attention(fa(norm(Y[s], L.n1)), L))
        del m, fa, fo
        # routes
        rx, ry = net.rms(X), net.rms(Y)
        zx = lambda t: X[t] / rx[t] * L.n2
        zy = lambda t: Y[t] / ry[t] * L.n2
        if L.R is not None:
            m = Sums(*L.R.shape)
            for s in CH:
                if s.start < Nt:
                    m.add(zy(s), zx(s) @ L.R)
            fr = product('r', m, L.R, fisher(stat('gr', i)), st=o.router)
            idx, share = net.route(torch.cat([fr(zy(s)) for s in CH]))
            ix, sx = net.route(torch.cat([zx(s) @ L.R for s in CH]))
            agree = (idx[Nt:, :, None] == ix[Nt:, None]).any(2).float().mean().item()
        else:
            idx, share = net.routes(Y, L)
            ix, sx, agree = idx, share, 1.
        rows, trows = groups(idx, E), groups(ix, E)
        uses = torch.tensor([(r < Nt).sum().item() for r, _ in rows], device=dev).float()
        # the mean covariance of the inputs of all experts
        base = torch.zeros(net.D, net.D, device=dev)
        mean = torch.zeros(net.D, device=dev)
        for s in CH:
            if s.start < Nt:
                z = zy(s)
                base.addmm_(z.T, z)
                mean += z.sum(0)
        mean /= Nt
        base = base / Nt - mean[:, None] * mean
        # importance of the columns: given that the expert is used, times how often that is
        h, w = L.D.shape[1], L.M.shape[2]
        ns, power = stat('uses', i), stat('power', i)
        gm = stat('gm', i) * S['N']
        typical = torch.stack([gm[:, :h].sum(), gm[:, h:].sum()]).repeat_interleave(h) / ns.sum() / h
        often = (uses / Nt).clamp(min=1 / Nt)
        if L.R is not None:
            often = often**o.usage * (net.top / E)**(1 - o.usage)
        cm = unit(fisher((gm + 64 * typical) / (ns[:, None] + 64)) * often[:, None])
        per = torch.where(ns > 0, power / ns.clamp(min=1), power.sum() / ns.sum())
        cd = unit(fisher(stat('gd', i).sum(0) / power.sum() * S['N']) * (per * often)[:, None])
        del gm
        # one pass over the experts of the teacher: outputs, and what is left when the student's routes are used
        want, left = torch.zeros_like(X), Y.neg()
        parts = chunks(E, o.group)
        sums = {}
        common = None
        ms = []

        def experts_in(part):
            """Moments for the gates of some experts."""
            out = []
            for e in range(part.start, part.stop):
                M, D = L.m(e), L.d(e)
                row, slot = rows[e]
                m = Sums(net.D, w)
                for t in chunks(len(row), PART):
                    r, g = row[t], share[row[t], slot[t]]
                    y = zx(r) @ M
                    left.index_add_(0, r, gated(y) @ D * -g[:, None])
                    k = r < Nt
                    m.add(zy(r[k]), y[k], g[k].square())
                row, slot = trows[e]
                for t in chunks(len(row), PART):
                    want.index_add_(0, row[t], gated(zx(row[t]) @ M) @ D * sx[row[t], slot[t], None])
                a, b, mu, my = m.moments()
                ne, n0 = m.w**2 / max(m.w2, 1e-30), o.prior  # as if n0 more usual tokens agreed with the teacher
                a, b = (ne * a + n0 * base) / (ne + n0), (ne * b + n0 * base @ M) / (ne + n0)
                if ne < 1:
                    mu, my = mean, mean @ M
                out.append((a, b, mu, my))
            return [torch.stack(v) for v in zip(*out)]

        for part in parts:
            xx, xy, mx, my = experts_in(part)
            W, U = fit(xx, xy, L.M[part].float(), o.damp, o.damp)
            if common is None:  # one scale for the inputs of all experts, from the first group
                u = uses[part] + 1
                common = step * ((U.diagonal(dim1=1, dim2=2).log() * u[:, None]).sum(0) / u.sum()).exp()
                most = torch.stack([(L.m(e).abs() / cm[e]).amax(1) for e in range(E)]).amax(0)
                common = torch.maximum(common, most / 3000)[None]
            ms.append(Matrix(W, U, common, cm[part], o.lam, True).center(mx, my, mean[None]))
            del W, U, xx, xy
        bits = torch.cat([m.bits for m in ms])
        rate.add('m', bits.sum(), L.M.numel())
        rate.add('m*', (bits * uses).sum() / uses.sum(), net.D * w)
        left += X
        left += want
        left *= o.correct / share.square().sum(1, keepdim=True)
        # the outputs of the experts: towards the teacher's expert and a share of the error that is left
        out, scale, db = torch.zeros_like(Y), rx.square().mean(), []
        for part, mm in zip(parts, ms):
            got, hs = [], []
            for e in range(part.start, part.stop):
                row, slot = rows[e]
                M, D = L.m(e), L.d(e)
                m = Sums(h, h + net.D)
                hs.append([])
                for t in chunks(len(row), PART):
                    r, g = row[t], share[row[t], slot[t]]
                    v = gated(mm(zy(r), e - part.start))
                    hs[-1].append(v)
                    k = r < Nt
                    r, g, v = r[k], g[k], v[k]
                    m.add(v, torch.cat([gated(zx(r) @ M), left[r] * g[:, None]], 1), g.square() / rx[r, 0].square() * scale)
                a, b, mu, my = m.moments()
                b, my = b[:, :h] @ D + b[:, h:], my[:h] @ D + my[h:]
                ne, n0 = m.w**2 / max(m.w2, 1e-30), o.prior / 4
                dia = torch.diag(stat('hid', i)[e] + 1e-12)
                got.append(((ne * a + n0 * dia) / (ne + n0), (ne * b + n0 * dia @ D) / (ne + n0), mu, my))
            xx, xy, mx, my = [torch.stack(v) for v in zip(*got)]
            W, U = fit(xx, xy, L.D[part].float(), o.damp, o.pull)
            p = Matrix(W, U, step * U.diagonal(dim1=1, dim2=2), cd[part], o.lam).center(mx, my)
            db.append(p.bits)
            for e in range(part.start, part.stop):
                row, slot = rows[e]
                for t, v in zip(chunks(len(row), PART), hs[e - part.start]):
                    out.index_add_(0, row[t], p(v, e - part.start) * share[row[t], slot[t], None])
            del W, U, xx, xy, p, hs
        bits = torch.cat(db)
        rate.add('d', bits.sum(), L.D.numel())
        rate.add('d*', (bits * uses).sum() / uses.sum(), h * net.D)
        X += want
        Y += out
        del want, out, left, ms, rows, trows, base
        d = [((Y[t] - X[t]).square().sum(1) / X[t].square().sum(1)).mean().item() for t in (slice(0, Nt), slice(Nt, N))]
        if i % o.every == 0 or i + 1 == count:
            log(f'layer {i}: {rate} | error {d[0]:.4f} new text {d[1]:.4f} same experts {agree:.3f} | '
                f'{time.time() - tick:.1f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    bits, weights = rate.total()
    log(f'{bits / 8e9:.2f} GB for {weights / 1e9:.2f} G weights: {bits / weights:.3f} bits, {time.time() - start:.0f} s')
    if count == c['num_hidden_layers']:
        both = [[x.to(dev) for x in h] for h in (head, ours)]
        compare(*both, net, X[Nt:], Y[Nt:], ids.flatten()[Nt:], names)


def last_product(files):
    return (files('lm_head.weight' if 'lm_head.weight' in files else 'model.embed_tokens.weight').float(),
            files('model.norm.weight').float())


def compare(first, second, net, X, Y, ids, names):
    """Distance between the answers of two networks from their last hidden states. first, second: table and norm."""
    (head, last), (head2, last2), T = first, second, net.T
    sums = {}
    for r, name in enumerate(names):
        s = slice(r * T, (r + 1) * T)
        p = (X[s] / net.rms(X[s]) * last @ head.T).log_softmax(-1)
        q = (Y[s] / net.rms(Y[s]) * last2 @ head2.T).log_softmax(-1)
        want = ids[s][1:, None]
        v = [(p.exp() * (p - q)).sum(-1).mean(), -p[:-1].gather(1, want).mean(), -q[:-1].gather(1, want).mean(),
             (p.argmax(-1) == q.argmax(-1)).float().mean()]
        sums.setdefault(name, []).append([float(x) for x in v])
    sums['all'] = [x for v in sums.values() for x in v]
    for name, v in sums.items():
        kl, a, b, same = np.mean(v, 0)
        log(f'  {name:6s} KL {kl:.4f}  loss {a:.4f} -> {b:.4f}  same first choice {same:.3f}')


def evaluate(files, other, test, names):
    """Runs the original and other weights over the test texts."""
    c, T = files.config, test.shape[1]
    net, n, start = Net(c, T), c['num_hidden_layers'], time.time()
    ids = torch.as_tensor(test, device=dev).long()
    X, Y = (f('model.embed_tokens.weight', 'cpu')[ids.flatten().cpu()].to(dev).float() for f in (files, other))
    for (_, L), (_, K) in zip(Loader(files, range(n)), Loader(other, range(n))):
        for Z, W in ((X, L), (Y, K)):
            for s in chunks(len(Z), 8 * T):
                x = Z[s]
                x = x + net.attention(x / net.rms(x) * W.n1 @ W.A, W) @ W.O
                z = x / net.rms(x) * W.n2
                Z[s] = x + mixture(z, W, *net.routes(z, W))
    log(f'{time.time() - start:.0f} s')
    compare(last_product(files), last_product(other), net, X, Y, ids.flatten(), names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['stats', 'run', 'test', 'gguf'])
    p.add_argument('model')
    p.add_argument('--data', default='/content/tokens.npz')
    p.add_argument('--stats', default='/content/stats.pt')
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--layers', type=int, default=0)
    p.add_argument('--step', type=float, default=1e-4)
    p.add_argument('--lam', type=float, default=.5)
    p.add_argument('--damp', type=float, default=.01)
    p.add_argument('--pull', type=float, default=.01)
    p.add_argument('--tests', type=int, default=8)
    p.add_argument('--prior', type=float, default=1024)
    p.add_argument('--usage', type=float, default=1)
    p.add_argument('--router', type=float, default=.125)
    p.add_argument('--correct', type=float, default=1)
    p.add_argument('--group', type=int, default=16)
    p.add_argument('--every', type=int, default=4)
    p.add_argument('--gguf', default='')
    p.add_argument('--table', type=float, default=1.8e-4)
    p.add_argument('--floor', type=float, default=1e-5)
    p.add_argument('--exact', action='store_true', help='without 8-bit inputs')
    o = p.parse_args()
    if o.what == 'test':
        return test_round()
    files, data = Files(o.model), np.load(o.data)
    if o.what == 'stats':
        statistics(files, data['train'][-o.rows:, :o.length], o.stats, o.layers)
        return
    pick = [i for i, x in enumerate(data['names']) if list(data['names'][:i]).count(x) < o.tests]
    if o.what == 'gguf':
        g = Gguf(o.gguf.split(','), files.config)
        log(f'{o.gguf}: {g.size() / 1e9:.2f} GB')
        evaluate(files, g, data['test'][pick, :o.length], data['names'][pick])
    else:
        global CODES
        CODES = not o.exact
        S = torch.load(o.stats)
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
