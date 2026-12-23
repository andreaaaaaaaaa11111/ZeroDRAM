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

    def __call__(self, name, where=dev):
        f = self.where[name]
        if f not in self.handles:
            self.handles[f] = safe_open(f'{self.path}/{f}', 'pt', device='cpu')
        return self.handles[f].get_tensor(name).to(where, non_blocking=True)


class Layer:
    """Matrices are [inputs, outputs]. A: queries, keys, values. M [E, D, 2h]: gate and up. D [E, h, D]."""

    def __init__(self, files, i):
        p = f'model.layers.{i}.'
        t = lambda name: files(p + name + '.weight').float()
        self.A = torch.cat([t('self_attn.q_proj'), t('self_attn.k_proj'), t('self_attn.v_proj')]).T.contiguous()
        self.O = t('self_attn.o_proj').T.contiguous()
        self.qn, self.kn = t('self_attn.q_norm'), t('self_attn.k_norm')
        self.n1, self.n2 = t('input_layernorm'), t('post_attention_layernorm')
        if p + 'mlp.gate.weight' in files:
            E = files.config['num_experts']
            self.R = t('mlp.gate').T.contiguous()
            name = lambda e, x: files(p + f'mlp.experts.{e}.{x}_proj.weight')
            self.M = torch.stack([torch.cat([name(e, 'gate'), name(e, 'up')]).T for e in range(E)]).float()
            self.D = torch.stack([name(e, 'down').T for e in range(E)]).float()
        else:
            self.R = None
            self.M = torch.cat([t('mlp.gate_proj'), t('mlp.up_proj')]).T[None].contiguous()
            self.D = t('mlp.down_proj').T[None].contiguous()


class Loader:
    """Layers in some order, the next one is read ahead."""

    def __init__(self, files, order):
        self.files, self.order = files, list(order)
        self.pool = concurrent.futures.ThreadPoolExecutor(1)

    def __iter__(self):
        wait = None
        for k, i in enumerate(self.order):
            layer = wait.result() if wait else Layer(self.files, i)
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


def mixture(z, L, idx, share, M=None, D=None):
    M, D = L.M if M is None else M, L.D if D is None else D
    out = torch.zeros(len(z), D.shape[-1], device=dev)
    for e, (row, slot) in enumerate(groups(idx, len(M))):
        if len(row):
            out.index_add_(0, row, gated(z[row] @ M[e]) @ D[e] * share[row, slot, None])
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
                    ym = z[row] @ L.M[e]
                    inner.append(ym)
                    h = gated(ym)
                    hid[e] += h.detach().square().sum(0)
                    out_ = out_.index_add(0, row, h @ L.D[e] * share[row, slot, None])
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
    return ((b - 1).clamp(min=0) * 128 + (b > 0) * 8).sum((1, 2)) + n * 32 + n / 32 * 256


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


def fit(xx, xy, W0, damp):
    """Least squares towards the targets, with a pull to W0. All [E, ..]. Returns W and U for the rounding."""
    U, s = factor(xx.clone(), damp)
    rhs = xy + damp * s.square()[:, :, None] * W0
    return U.transpose(1, 2) @ (U @ rhs), U


def fisher(g, floor=.1):
    return g + floor * g.mean(-1, keepdim=True)


def compress(files, S, train, test, names, o):
    c = files.config
    T, count = train.shape[1], o.layers or c['num_hidden_layers']
    net, E = Net(c, T), max(c.get('num_experts', 0), 1)
    ids = torch.as_tensor(np.concatenate([train, test]), device=dev).long()
    N, Nt = ids.numel(), train.size
    assert len(train) % 16 == 0
    table = files('model.embed_tokens.weight').float()
    X = table[ids.flatten()]
    Y = X.clone()  # teacher X, student Y
    del table
    total, rate, start = 0., {}, time.time()
    step, lam = o.step, o.lam
    CH = chunks(N, 16 * T)
    fitrows = chunks(Nt, 16 * T)
    unit = lambda imp: .5 / imp.sqrt()

    def note(part, bits, weights):
        rate.setdefault(part, [0., 0]) 
        rate[part][0] += float(bits)
        rate[part][1] += weights

    def product(part, m, W0, imp, st=1., damp=None):
        """Fits and rounds one matrix. Returns it as a function of the inputs."""
        xx, xy, mx, my = m.moments()
        W, U = fit(xx[None], xy[None], W0[None], o.damp if damp is None else damp)
        cs = unit(imp)[None]
        a = step * st * U.diagonal(dim1=1, dim2=2)
        q, kind = rounded(W, U, a, cs, lam)
        note(part, size(kind, W.shape[2]).sum(), W[0].numel())
        Q = q[0].float() * .25 * a[0][:, None] * cs[0]
        b = my - mx @ Q
        return lambda x: x @ Q + b

    for i, L in Loader(files, range(count)):
        tick = time.time()
        norm = lambda x, n: x / net.rms(x) * n
        # queries, keys, values
        m = Sums(*L.A.shape)
        for s in fitrows:
            m.add(norm(Y[s], L.n1), norm(X[s], L.n1) @ L.A)
        fa = product('a', m, L.A, fisher(S['ga', i].to(dev)))
        # the output of the attention: towards the residual stream of the teacher
        m = Sums(*L.O.shape)
        late = []
        for s in CH:
            hx = net.attention(norm(X[s], L.n1) @ L.A, L)
            X[s] += hx @ L.O
            if s.start < Nt:
                r = X[s].square().mean(1)
                m.add(net.attention(fa(norm(Y[s], L.n1)), L), X[s] - Y[s], r.mean() / r)
        fo = product('o', m, L.O, fisher(S['go', i].to(dev)))
        for s in CH:
            Y[s] += fo(net.attention(fa(norm(Y[s], L.n1)), L))
        del m, fa, fo
        # routes
        rx, ry = net.rms(X), net.rms(Y)
        zx = lambda t: X[t] / rx[t] * L.n2
        zy = lambda t: Y[t] / ry[t] * L.n2
        if L.R is not None:
            m = Sums(*L.R.shape)
            for s in fitrows:
                m.add(zy(s), zx(s) @ L.R)
            fr = product('r', m, L.R, fisher(S['gr', i].to(dev)), st=o.router)
            idx, share = net.route(torch.cat([fr(zy(s)) for s in CH]))
            ix, sx = net.route(torch.cat([zx(s) @ L.R for s in CH]))
            agree = (idx[Nt:, :, None] == ix[Nt:, None]).any(2).float().mean().item()
        else:
            idx, share = net.routes(Y, L)
            ix, sx, agree = idx, share, 1.
        rows, lrows = groups(idx, E), groups(ix, E)
        uses = torch.tensor([(r < Nt).sum().item() for r, _ in rows], device=dev).float()
        # the teacher
        want = torch.zeros_like(X)
        for e, (row, slot) in enumerate(lrows):
            for t in chunks(len(row), 65536):
                want.index_add_(0, row[t], gated(zx(row[t]) @ L.M[e]) @ L.D[e] * sx[row[t], slot[t], None])
        nx = X + want
        del want
        # the mean covariance of the inputs of all experts
        base = Sums(net.D, 1)
        for s in fitrows:
            z = zy(s)
            base.add(z, z[:, :1])
        bxx, _, bx, _ = base.moments()
        # experts: gate and up
        k, w = L.M.shape[1:]
        h = L.D.shape[1]
        gm, gd = S['gm', i].to(dev), S['gd', i].to(dev)
        n_s = S['uses', i].to(dev)
        typical = torch.stack([gm[:, :h].sum(), gm[:, h:].sum()]).repeat_interleave(h) / n_s.sum() / h
        cond = (gm * S['N'] + 64 * typical * S['N']) / (n_s[:, None] + 64)  # given that the expert is used
        often = (uses / Nt).clamp(min=1 / Nt)
        often = often**o.usage * (net.top / E)**(1 - o.usage) if L.R is not None else often
        imp = fisher(cond) * often[:, None]
        Mq, Mb, zs, bits = torch.empty_like(L.M), torch.empty(E, w, device=dev), [], 0
        diag = []
        some = chunks(E, o.group)
        fits = []
        for part in some:
            xx, xy, mx, my, eff = [], [], [], [], []
            for e in range(part.start, part.stop):
                row, slot = rows[e]
                keep = row < Nt
                row, slot = row[keep], slot[keep]
                m = Sums(k, w)
                for t in chunks(len(row), 65536):
                    m.add(zy(row[t]), zx(row[t]) @ L.M[e], share[row[t], slot[t]].square())
                a, b, mu, my_ = m.moments()
                n0 = o.prior
                ne = m.w**2 / max(m.w2, 1e-30)
                # as if n0 more tokens with the usual inputs agreed with the teacher
                a = (ne * a + n0 * bxx) / (ne + n0)
                b = (ne * b + n0 * bxx @ L.M[e]) / (ne + n0)
                if ne < 1:
                    mu, my_ = bx, bx @ L.M[e]
                xx.append(a), xy.append(b), mx.append(mu), my.append(my_)
            W, U = fit(torch.stack(xx), torch.stack(xy), L.M[part], o.damp)
            fits.append((W, U, torch.stack(mx), torch.stack(my)))
            diag.append(U.diagonal(dim1=1, dim2=2).log())
        dg = torch.cat(diag)
        common = step * ((dg * uses[:, None]).sum(0) / uses.sum()).exp()
        cs = unit(imp)
        big = 0.
        for part, (W, U, mx, my) in zip(some, fits):
            big = max(big, (W / common[:, None] / cs[part][:, None]).abs().max().item())
            q, kind = rounded(W, U, common, cs[part], lam)
            Mq[part] = q.float() * .25 * common[:, None] * cs[part][:, None]
            sz = size(kind, w)
            zs.append(sz)
            Mb[part] = my - (mx[:, None] @ Mq[part])[:, 0]
        fits.clear()
        bm = torch.cat(zs)
        note('m', bm.sum(), L.M.numel())
        note('m, by use', (bm * uses).sum() / uses.sum(), k * w)
        # experts: down. The targets are the outputs of the teacher's expert and a share of the error that is left.
        left = nx - Y
        for e, (row, slot) in enumerate(rows):
            for t in chunks(len(row), 65536):
                left.index_add_(0, row[t], gated(zx(row[t]) @ L.M[e]) @ L.D[e] * -share[row[t], slot[t], None])
        left *= o.correct / share.square().sum(1, keepdim=True)
        Dq, Db, zs = torch.empty_like(L.D), torch.empty(E, net.D, device=dev), []
        gx2 = gd.sum(0) / S['power', i].sum() * S['N']
        for part in some:
            xx, xy, mx, my = [], [], [], []
            for e in range(part.start, part.stop):
                row, slot = rows[e]
                keep = row < Nt
                row, slot = row[keep], slot[keep]
                m = Sums(h, net.D)
                for t in chunks(len(row), 65536):
                    g = share[row[t], slot[t]]
                    r = rx[row[t], 0].square()
                    m.add(gated(zy(row[t]) @ Mq[e] + Mb[e]), gated(zx(row[t]) @ L.M[e]) @ L.D[e] + left[row[t]] * g[:, None], g.square() / r * rx.square().mean())
                a, b, mu, my_ = m.moments()
                ne = m.w**2 / max(m.w2, 1e-30)
                n0 = o.prior / 4
                dia = torch.diag(S['hid', i][e].to(dev) + 1e-12)
                a = (ne * a + n0 * dia) / (ne + n0)
                b = (ne * b + n0 * dia @ L.D[e]) / (ne + n0)
                xx.append(a), xy.append(b), mx.append(mu), my.append(my_)
            W, U = fit(torch.stack(xx), torch.stack(xy), L.D[part], o.damp)
            a = step * U.diagonal(dim1=1, dim2=2)
            pwr = S['power', i].to(dev)[part] / n_s[part].clamp(min=1)
            pwr = torch.where(n_s[part] > 0, pwr, S['power', i].sum().to(dev) / n_s.sum())
            cd = unit(fisher(gx2) * (pwr * often[part])[:, None])
            q, kind = rounded(W, U, a, cd, lam)
            Dq[part] = q.float() * .25 * a[:, :, None] * cd[:, None]
            zs.append(size(kind, net.D))
            Db[part] = torch.stack(my) - (torch.stack(mx)[:, None] @ Dq[part])[:, 0]
        bd = torch.cat(zs)
        note('d', bd.sum(), L.D.numel())
        note('d, by use', (bd * uses).sum() / uses.sum(), h * net.D)
        out = torch.zeros_like(Y)
        for e, (row, slot) in enumerate(rows):
            for t in chunks(len(row), 65536):
                out.index_add_(0, row[t], (gated(zy(row[t]) @ Mq[e] + Mb[e]) @ Dq[e] + Db[e]) * share[row[t], slot[t], None])
        Y += out
        X = nx
        del out, left, Mq, Dq, rows, lrows
        d = (Y[Nt:] - X[Nt:]).square().sum() / X[Nt:].square().sum()
        d0 = (Y[:Nt] - X[:Nt]).square().sum() / X[:Nt].square().sum()
        if i % o.every == 0 or i + 1 == count:
            r = ' '.join(f'{p} {v[0] / v[1]:.2f}' for p, v in rate.items())
            log(f'layer {i}: {r} | error {d0.item():.4f} new text {d.item():.4f} same experts {agree:.3f} largest {big:.0f} | '
                f'{time.time() - tick:.1f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    bits = sum(v[0] for p, v in rate.items() if 'by use' not in p)
    weights = sum(v[1] for p, v in rate.items() if 'by use' not in p)
    log(f'{bits / 8e9:.2f} GB for {weights / 1e9:.2f} G weights: {bits / weights:.3f} bits, {time.time() - start:.0f} s')
    if count == c['num_hidden_layers']:
        head = files('lm_head.weight' if 'lm_head.weight' in files else 'model.embed_tokens.weight').float()
        last = files('model.norm.weight').float()
        kl, nll0, nll1, same, n = {}, {}, {}, {}, {}
        for r, name in enumerate(names):
            s = slice(Nt + r * T, Nt + (r + 1) * T)
            p = (X[s] / net.rms(X[s]) * last @ head.T).log_softmax(-1)
            q = (Y[s] / net.rms(Y[s]) * last @ head.T).log_softmax(-1)
            want = ids.flatten()[s][1:]
            add = lambda d, v: d.__setitem__(name, d.get(name, 0.) + v)
            add(kl, (p.exp() * (p - q)).sum(-1).mean().item())
            add(nll0, -p[:-1].gather(1, want[:, None]).mean().item())
            add(nll1, -q[:-1].gather(1, want[:, None]).mean().item())
            add(same, (p.argmax(-1) == q.argmax(-1)).float().mean().item())
            add(n, 1)
        for name in n:
            log(f'  {name:6s} KL {kl[name] / n[name]:.4f}  loss {nll0[name] / n[name]:.4f} -> {nll1[name] / n[name]:.4f}  same first choice {same[name] / n[name]:.3f}')
        log(f'KL {sum(kl.values()) / len(names):.4f}  loss {sum(nll0.values()) / len(names):.4f} -> {sum(nll1.values()) / len(names):.4f}  same {sum(same.values()) / len(names):.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['stats', 'run', 'test'])
    p.add_argument('model')
    p.add_argument('--data', default='/content/tokens.npz')
    p.add_argument('--stats', default='/content/stats.pt')
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--layers', type=int, default=0)
    p.add_argument('--step', type=float, default=1e-4)
    p.add_argument('--lam', type=float, default=.5)
    p.add_argument('--damp', type=float, default=.01)
    p.add_argument('--prior', type=float, default=1024)
    p.add_argument('--usage', type=float, default=1)
    p.add_argument('--router', type=float, default=.125)
    p.add_argument('--correct', type=float, default=1)
    p.add_argument('--group', type=int, default=16)
    p.add_argument('--every', type=int, default=4)
    o = p.parse_args()
    if o.what == 'test':
        return test_round()
    files, data = Files(o.model), np.load(o.data)
    if o.what == 'stats':
        statistics(files, data['train'][-o.rows:, :o.length], o.stats, o.layers)
    else:
        S = torch.load(o.stats)
        compress(files, S, data['train'][:o.rows, :o.length], data['test'][:, :o.length], data['names'], o)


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
