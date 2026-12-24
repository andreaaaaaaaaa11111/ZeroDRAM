"""Compresses Qwen4-35B-A3B (32 billion numbers of experts, a table with 20 billion for n-grams) on one GPU. See README.md.

    qwen4.py texts MODEL --data OLD.npz --old OLDMODEL --out TEXTS.npz    the same texts with the tokens of this model
    qwen4.py check MODEL --data TEXTS.npz                                  the loss of the original
    qwen4.py statistics MODEL --data TEXTS.npz --statistics FILE.pt
    qwen4.py run MODEL --data TEXTS.npz --statistics FILE.pt --parts FOLDER
    qwen4.py grams MODEL --parts FOLDER                                    the whole table of n-grams
    qwen4.py join MODEL --parts FOLDER --out FILE.zdram                    writes the file. Needs no GPU
    qwen4.py compare MODEL --keep STATES.pt --file FILE.zdram              what the engine answers, against the original

Finished layers stay in the folder."""
import argparse
import concurrent.futures
import json
import math
import os
import pickle
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

import compress
from compress import Matrix, Output, Report, Sums, Table, chunks, dev, fisher, fit, gated, groups, level, log, nest, pairs, spread
from deepseek import parts_of, pinned

P, B, UNIT, BLOCK = 'model.language_model.', 4, 128, 64
MASK = (1 << 64) - 1


def Files(path):
    f = compress.Files(path)
    f.config = f.config.get('text_config', f.config)
    return f


def unit(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def padded(x):
    """[inputs, outputs] with a multiple of 32 outputs."""
    return F.pad(x, (0, -x.shape[1] % 32)).contiguous()


# ---------------------------------------------------------------------------------------------------------- n-grams
def split(v):
    v = (v + 0x9E3779B97F4A7C15) & MASK
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK
    return v ^ (v >> 31)


class Grams:
    """The table of n-grams: which rows belong to a text, and the rows themselves."""

    def __init__(self, files):
        c, self.files = files.config, files
        self.stop = c['eos_token_id'][0] if isinstance(c['eos_token_id'], list) else c['eos_token_id']
        n, half = c['ngram_size'], ((1 << 63) - 1) // c['vocab_size'] // 2
        self.factor = [2 * (split((c.get('seed', 1234) + 0x9E3779B97F4A7C15 * (i + 1)) & MASK) % half) + 1 for i in range(n)]
        self.each = c['heads_per_ngram']
        self.prime, self.first, x = [], [], c['ngram_vocab_size_base'] - 1
        while len(self.prime) < (n - 1) * self.each:
            x += 1
            if x % 2 and all(x % d for d in range(3, math.isqrt(x) + 1, 2)):
                self.first.append(sum(self.prime))
                self.prime.append(x)
        p = P + 'layers.1.ple.ple_embedding.ngram_embedding.shard_'
        self.names = [f'{p}{i}.weight' for i in range(sum(k.startswith(p) for k in files.where))]
        self.total = self.first[-1] + self.prime[-1]
        self.size = len(files(self.names[0], 'cpu'))
        self.scale = torch.cat([self.read(a, a + 4096).float().square().mean().sqrt()[None] for a in self.first])

    def rows(self, ids):
        """ids [texts, tokens] -> rows of the table [texts, tokens, heads]."""
        ids = np.asarray(ids).astype('i8')
        one = np.concatenate([np.full((len(ids), 1), self.stop), ids[:, :-1]], 1)
        two = np.concatenate([np.full((len(ids), 1), self.stop), one[:, :-1]], 1)
        two = np.where(one == self.stop, self.stop, two)
        mixed = ids * self.factor[0] ^ one * self.factor[1]
        out = []
        for h, (p, a) in enumerate(zip(self.prime, self.first)):
            if h == self.each:
                mixed = mixed ^ two * self.factor[2]
            out.append(mixed % p + a)
        return np.stack(out, -1)

    def read(self, a, b):
        parts = []
        while a < b:
            i, r = divmod(a, self.size)
            n = min(b - a, self.size - r)
            parts.append(self.files(self.names[i], 'cpu')[r:r + n])
            a += n
        return torch.cat(parts)

    def fetch(self, rows):
        """Rows [..] -> their numbers [.., 128], in main memory."""
        flat = torch.as_tensor(rows).flatten()
        out = torch.empty(len(flat), UNIT, dtype=torch.bfloat16)
        order = flat.argsort()
        ends = torch.bincount(flat // self.size, minlength=len(self.names)).cumsum(0).tolist()
        for k in self.names:
            self.files(k, 'cpu')

        def one(i):
            o = order[ends[i - 1] if i else 0:ends[i]]
            if len(o):
                out[o] = self.files(self.names[i], 'cpu')[flat[o] - i * self.size]
        list(concurrent.futures.ThreadPoolExecutor(12).map(one, range(len(ends))))
        return out.view(*rows.shape, UNIT)

    def texts(self, ids, code, path):
        """What the table has for texts: numbers [tokens, 16 * 128] in main memory and codes [tokens, 16, 24]. With a path
        both wait on the disk, also for a later run with the same texts."""
        rows = self.rows(ids)
        heads, flat = rows.shape[-1], torch.as_tensor(rows).flatten()
        path = path and f'{path}.{zlib.crc32(flat.numpy()):08x}'
        count, one = len(flat) * UNIT, torch.bfloat16
        if path and os.path.exists(path + '.npy'):
            x, y = torch.from_file(path, True, count, dtype=one), torch.as_tensor(np.load(path + '.npy'))
        else:
            x = self.fetch(flat)
            _, same = flat.unique(return_inverse=True)  # every row once
            at = torch.empty(int(same.max()) + 1, dtype=torch.long).scatter_(0, same, torch.arange(len(flat)))
            log(f'{len(flat)} rows of n-grams, {len(at)} different ones')
            y = torch.cat([code.encode((x[i].float() / self.scale[i % heads][:, None]).to(dev)).cpu() for i in at.split(1 << 13)])[same]
            if path:
                x = torch.from_file(path, True, count, dtype=one).copy_(x.flatten())
                np.save(path + '.npy', y.numpy())
        return x.view(-1, heads * UNIT), y.view(-1, heads, y.shape[-1]).to(dev)

    def code(self, path):
        """The book that a file keeps, or a new one."""
        if path and os.path.exists(path):
            return Code(torch.as_tensor(np.load(path)))
        some = np.random.default_rng(0).integers(0, self.total, 1 << 17)
        scale = self.scale[np.searchsorted(self.first, some, 'right') - 1][:, None]
        code = Code.learn((self.fetch(some) / scale).to(dev).float())
        if path:
            np.save(path, code.book.cpu().numpy())
        return code

    def scales(self, n, first=0):
        """The sizes of the numbers in rows of the table from this one on."""
        head = torch.bucketize(torch.arange(first, first + n), torch.tensor(self.first), right=True) - 1
        return self.scale[head][:, None]


class Code:
    """A row of 128 numbers as a ring of 192 bits. Every two numbers are those of the book for WINDOW bits, which start
    3 bits after those of the two before."""
    STEP, COUNT, WINDOW = 3, 2, 10

    def __init__(self, book):
        self.book, self.old = book.to(dev).float(), 1 << self.WINDOW - self.STEP  # states

    def search(self, x):
        """x [n, 128] -> the numbers of the book [n, 64] with a small error, a closed ring for most rows."""
        n, m, new = len(x), x.shape[1] // self.COUNT, 1 << self.STEP
        x = x.view(n, m, self.COUNT)
        far = self.book.square().sum(1) - 2 * x @ self.book.T  # the rest does not change the choice
        cost, back = torch.zeros(n, self.old, device=dev), []
        for i in [*range(m)] * 2:
            cost, low = (far[:, i] + cost.repeat(1, new)).view(n, self.old, new).min(2)
            back.append(low.byte())
        state, out = cost.argmin(1), torch.empty(n, 2 * m, dtype=torch.long, device=dev)
        for i in range(2 * m - 1, -1, -1):
            out[:, i] = state << self.STEP | back[i].gather(1, state[:, None])[:, 0]
            state = out[:, i] & self.old - 1
        return out[:, m // 2:m // 2 + m].roll(m // 2, 1)

    def encode(self, x):
        low = self.search(x) & (1 << self.STEP) - 1
        bits = (low[:, :, None] >> torch.arange(self.STEP, device=dev) & 1).flatten(1).view(len(x), -1, 8)
        return (bits << torch.arange(8, device=dev)).sum(2).byte()

    def decode(self, b):
        """Bytes [.., 24] -> numbers [.., 128]."""
        bits = (b[..., None].long() >> torch.arange(8, device=b.device) & 1).flatten(-2)
        at = torch.arange(0, bits.shape[-1], self.STEP, device=b.device)[:, None] + torch.arange(self.WINDOW, device=b.device)
        code = (bits[..., at % bits.shape[-1]] << torch.arange(self.WINDOW, device=b.device)).sum(-1)
        return self.book[code].flatten(-2)

    @classmethod
    def learn(cls, x, laps=40):
        """A book for rows like these."""
        gen = torch.Generator(dev).manual_seed(0)
        code = cls(torch.randn(1 << cls.WINDOW, cls.COUNT, generator=gen, device=dev))
        for lap in range(laps):
            total, count, error = torch.zeros_like(code.book), torch.zeros(len(code.book), device=dev), 0
            for s in chunks(len(x), 1 << 15):
                c, y = code.search(x[s]).flatten(), x[s].view(-1, cls.COUNT)
                total.index_add_(0, c, y)
                count.index_add_(0, c, torch.ones(len(c), device=dev))
                error += (y - code.book[c]).square().sum().item()
            # numbers that nobody uses get a place next to those that are used most
            lost = count < 8
            code.book = torch.where(lost[:, None], code.book * .9 + .3 * torch.randn(code.book.shape, generator=gen, device=dev),
                                    total / count.clamp(min=1)[:, None])
            if lap % 10 == 9 or not lap:
                log(f'book {lap + 1}: error {error / x.square().sum().item():.4f}, {int(lost.sum())} unused')
        return code


# ----------------------------------------------------------------------------------------------------------- layers
class Gate:
    """What the branches of the state give to the next part, and what of its result every branch gets. down: the inner
    numbers, then one number for every branch."""

    def __init__(self, files, p, shares=True):
        t = lambda k: files(f'{p}{k}.weight', 'cpu').float()
        self.n, down = 1 + t('hc_norm').flatten(), t('input_mix_weight_down')
        self.rank = len(down)
        self.down = torch.cat([down, t('block_inject_weight')]) if shares else down
        self.down, self.up = padded(self.down.T / B), t('input_mix_weight_up').T.contiguous()

    def cuda(self):
        self.n, self.down, self.up = (x.to(dev) for x in (self.n, self.down, self.up))
        return self

    def reorder(self, four):
        self.n, self.down, self.up = self.n[four], self.down[four], self.up[:, four]

    def flat(self, H):
        return (unit(H)).flatten(1) * self.n

    def inner(self, y):
        return F.silu(y[:, :self.rank])

    def shares(self, y):
        return 2 * y[:, self.rank:self.rank + B].sigmoid()

    def join(self, n, y):
        return (n * y.sigmoid()).unflatten(1, (B, -1)).mean(1)

    def __call__(self, H, seen=lambda k, x: x):
        """The input of the next part, and the shares."""
        n = self.flat(H)
        y = seen('down', n @ self.down)
        return self.join(n, seen('up', self.inner(y) @ self.up)), self.shares(y) if y.shape[1] > self.rank else None


class Layer:
    """Matrices are [inputs, outputs]. A of a recurrence: queries, keys, values, gates, steps, decays. A of an attention:
    queries, keys, values, gates, the queries and the key of the index. M: 16 gates, 16 columns of up, and so on. The
    last expert is the one that all tokens use, the last score of the router its gate. K: for the n-grams."""

    def __init__(self, files, net, i):
        p = f'{P}layers.{i}.'
        t = lambda k: files(p + k + '.weight', 'cpu').float()
        raw = lambda k: files(p + k, 'cpu')
        self.linear = files.config['layer_types'][i] == 'linear_attention'
        self.first, self.second = (Gate(files, f'{p}{k}_hyper_connection.') for k in ('attn', 'mlp'))
        if self.linear:
            q = 'linear_attn.'
            self.A = torch.cat([t(q + 'in_proj_' + k) for k in ('qkv', 'z', 'b', 'a')]).T.contiguous()
            self.shift = torch.zeros(self.A.shape[1])
            self.shift[-net.VH:] = raw(q + 'dt_bias').float().flatten()
            self.conv, self.rate = t(q + 'conv1d'), -raw(q + 'A_log').float().flatten().exp()
            self.norm, self.O = t(q + 'norm'), t(q + 'out_proj').T.contiguous()
        else:
            q = 'self_attn.'
            a, turned = t(q + 'q_proj').unflatten(0, (net.H, 2, net.HD)), net.turned.cpu()
            k, v = (t(q + x + '_proj').unflatten(0, (net.G, net.HD)) for x in 'kv')
            some = turned[:UNIT]
            index = t(q + 'indexer.index_qk_proj').unflatten(0, (-1, UNIT))[:, some]
            self.A = torch.cat([x.flatten(0, 1) for x in (a[:, 0, turned], k[:, turned], v, a[:, 1], index)]).T.contiguous()
            self.shift = torch.zeros(self.A.shape[1])
            self.qn, self.kn = (1 + t(q + x + '_norm')[turned] for x in 'qk')
            self.iq, self.ik = (1 + t(f'{q}indexer.{x}_layernorm')[some] for x in 'qk')
            self.O = t(q + 'o_proj').T.contiguous()
        self.R = padded(torch.cat([t('mlp.gate'), t('mlp.shared_expert_gate')]).T)
        both = [torch.cat([t(f'mlp.shared_expert.{x}_proj') for x in ('gate', 'up')])[None], t('mlp.shared_expert.down_proj')[None]]
        self.M, self.W = (torch.cat([raw(f'mlp.experts.{k}_proj'), x.to(torch.bfloat16)]) for k, x in zip(('gate_up', 'down'), both))
        self.K = None
        if i + 1 in files.config['ple_layer_ids']:
            v = lambda k: 1 + t('ple.' + k).view(B, -1)
            self.K = torch.cat([t('ple.key_proj'), t('ple.value_proj')]).T.contiguous()
            self.pg, self.pn, self.pc = v('norm_key') * v('norm_query') / net.D**.5, v('norm_conv'), t('ple.conv1d')

    def cuda(self, net):
        for k, v in vars(self).items():
            if torch.is_tensor(v) and k not in 'MW':
                setattr(self, k, v.to(dev))
        self.first.cuda(), self.second.cuda()
        self.M = self.M.to(dev)[:, pairs(torch.arange(net.hidden, device=dev))].transpose(1, 2).contiguous()
        self.W = self.W.to(dev).transpose(1, 2).contiguous()
        return self

    def reorder(self, resid, hidden):
        four = (torch.arange(B, device=dev)[:, None] * len(resid) + resid).flatten()
        self.first.reorder(four), self.second.reorder(four)
        self.A, self.O, self.R = self.A[resid], self.O[:, resid], self.R[resid]
        back = pairs(torch.arange(hidden.shape[1], device=dev)).argsort()  # where a column is now
        for e in range(len(self.M)):
            self.M[e] = self.M[e][resid][:, back[pairs(hidden[e])]]
            self.W[e] = self.W[e][hidden[e]][:, resid]
        if self.K is not None:
            self.K = self.K[:, torch.cat([four, four[-1:] * 0 + B * len(resid) + resid])]
            self.pg, self.pn, self.pc = self.pg[:, resid], self.pn[:, resid], self.pc[four]

    def away(self, M, W):
        """The experts go back to main memory, which leaves the GPU more room."""
        self.M, self.W = M.copy_(self.M), W.copy_(self.W)

    def m(self, e):
        return self.M[e].to(dev, non_blocking=True).float()

    def d(self, e):
        return self.W[e].to(dev, non_blocking=True).float()


class Loader:
    """Layers in some order, the next one is read ahead."""

    def __init__(self, files, net, order):
        self.files, self.net, self.order = files, net, list(order)

    def __iter__(self):
        pool = concurrent.futures.ThreadPoolExecutor(1)
        wait = pool.submit(Layer, self.files, self.net, self.order[0])
        for k, i in enumerate(self.order):
            layer = wait.result().cuda(self.net)
            wait = pool.submit(Layer, self.files, self.net, self.order[k + 1]) if k + 1 < len(self.order) else None
            yield i, layer
            del layer
        pool.shutdown()


class Net:
    def __init__(self, c, T):
        self.T, self.D, self.count = T, c['hidden_size'], c['num_hidden_layers']
        self.H, self.G, self.HD = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        self.KH, self.VH = c['linear_num_key_heads'], c['linear_num_value_heads']
        self.E, self.top, self.hidden = c['num_experts'] + 1, c['num_experts_per_tok'], c['moe_intermediate_size']
        self.some = int(self.HD * c['partial_rotary_factor'])
        assert UNIT == c['linear_key_head_dim'] == c['linear_value_head_dim'] == c['indexer_head_dim'] and self.some == 64
        x = torch.arange(self.some // 2, device=dev).view(-1, 16)
        self.turned = torch.cat([torch.cat([x, x + self.some // 2], 1).flatten(), torch.arange(self.some, self.HD, device=dev)])
        self.theta = c['rope_parameters']['rope_theta']
        turn = torch.arange(T, device=dev)[:, None] / self.theta**(torch.arange(0, self.some, 2, device=dev) / self.some)
        self.cos, self.sin = turn.cos().view(T, 1, -1, 16), turn.sin().view(T, 1, -1, 16)

    def turn(self, x):
        """x [texts, T, heads, dimensions]."""
        u, v = x[..., :self.some].unflatten(-1, (-1, 2, 16)).unbind(-2)
        y = torch.stack([u * self.cos - v * self.sin, v * self.cos + u * self.sin], -2).flatten(-3)
        return torch.cat([y, x[..., self.some:]], -1)

    def attention(self, y, L):
        a = y[:, :(2 * self.H + 2 * self.G) * self.HD].view(-1, self.T, 2 * self.H + 2 * self.G, self.HD)
        q, k, v, g = a.split([self.H, self.G, self.G, self.H], 2)
        q, k = self.turn(unit(q) * L.qn).transpose(1, 2), self.turn(unit(k) * L.kn).transpose(1, 2)
        s = self.H // self.G
        o = F.scaled_dot_product_attention(q, k.repeat_interleave(s, 1), v.transpose(1, 2).repeat_interleave(s, 1), is_causal=True)
        return (o.transpose(1, 2) * g.sigmoid()).flatten(2).flatten(0, 1)

    def recurrence(self, y, L):
        T, KH, VH = self.T, self.KH, self.VH
        y = y.view(-1, T, y.shape[1])
        C, s, n = (2 * KH + VH) * UNIT, VH // KH, len(y)
        u = F.pad(y[..., :C].transpose(1, 2), (L.conv.shape[-1] - 1, 0))
        u = F.silu(F.conv1d(u, L.conv, groups=C)).transpose(1, 2)
        q, k, val = u.split([KH * UNIT, KH * UNIT, VH * UNIT], -1)
        z, step, decay = y[..., C:].split([VH * UNIT, VH, VH], -1)
        one = lambda a: a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6)
        q = (one(q.view(n, T, KH, UNIT)) / UNIT**.5).transpose(1, 2)
        k = one(k.view(n, T, KH, UNIT)).transpose(1, 2)
        val, beta, g = val.view(n, T, VH, UNIT).transpose(1, 2), step.sigmoid().transpose(1, 2), (L.rate * F.softplus(decay)).transpose(1, 2)
        S, out, eye = torch.zeros(n, VH, UNIT, UNIT, device=dev), [], torch.eye(BLOCK, device=dev)
        many = lambda m: m.repeat_interleave(s, 1)
        for a in range(0, T, BLOCK):
            t = slice(a, a + BLOCK)
            K, Q = k[:, :, t], q[:, :, t]
            cum = g[:, :, t].cumsum(-1)
            fade = (cum[..., :, None] - cum[..., None, :]).tril().exp().tril()
            e, b = cum.exp()[..., None], beta[:, :, t, None]
            lower = b * (many(K @ K.mT) * fade).tril(-1)
            K, qk, Q = many(K), many(Q @ K.mT), many(Q)
            d = torch.linalg.solve_triangular(eye + lower, b * (val[:, :, t] - e * (K @ S)), upper=False, unitriangular=True)
            out.append(e * (Q @ S) + (qk * fade) @ d)
            last = cum[..., -1:, None]
            S = last.exp() * S + (K * (last - cum[..., None]).exp()).mT @ d
        out = unit(torch.cat(out, 2).transpose(1, 2)) * L.norm * z.reshape(n, T, VH, UNIT).sigmoid()
        return out.flatten(2).flatten(0, 1)

    def inside(self, y, L):
        return self.recurrence(y, L) if L.linear else self.attention(y, L)

    def route(self, y):
        """Experts [N, top + 1] and their shares."""
        s, i = y[:, :self.E - 1].topk(self.top, -1)
        return torch.cat([i, torch.full_like(i[:, :1], self.E - 1)], 1), torch.cat([s.softmax(-1), y[:, self.E - 1:self.E].sigmoid()], 1)

    def weights(self, y, idx):
        return torch.cat([y.gather(1, idx[:, :self.top]).softmax(-1), y[:, self.E - 1:self.E].sigmoid()], 1)

    def mixture(self, z, L, idx, share):
        out = torch.zeros_like(z)
        for e, (row, slot) in enumerate(groups(idx, self.E)):
            if len(row):
                out.index_add_(0, row, gated(z[row] @ L.m(e)) @ L.d(e) * share[row, slot, None])
        return out

    def lexical(self, H, y, L):
        """The states with what the n-grams add. y [N, 5 D]: keys for every branch, then the values."""
        key, value = y[:, :B * self.D].view_as(H), y[:, None, B * self.D:]
        g = (unit(key) * unit(H) * L.pg).sum(-1, keepdim=True)
        z = (g.abs().clamp(min=1e-6).sqrt() * g.sign()).sigmoid() * value
        u = (unit(z) * L.pn).view(-1, self.T, B * self.D).transpose(1, 2)
        far = 3
        u = F.silu(F.conv1d(F.pad(u, ((L.pc.shape[-1] - 1) * far, 0)), L.pc, groups=len(L.pc), dilation=far))
        return H + z + u.transpose(1, 2).reshape(z.shape)

    def before(self, L, h, e, seen=lambda k, x: x):
        """The states after the attention, what the experts get, and the shares of the branches in their result."""
        if L.K is not None:
            h = self.lexical(h, seen('gk', e @ L.K), L)
        x, w = L.first(h, lambda k, x: seen(k + '1', x))
        seen('x1', x)
        o = self.inside(seen('ga', x @ L.A + L.shift), L)
        seen('x4', o)
        h = h + seen('gx', o @ L.O)[:, None] * w[..., None]
        z, w = L.second(h, lambda k, x: seen(k + '2', x))
        seen('x2', z)
        return h, z, w

    def layer(self, L, h, e):
        h, z, w = self.before(L, h, e)
        return h + self.mixture(z, L, *self.route(z @ L.R))[:, None] * w[..., None]


# ------------------------------------------------------------------------------------------------------------ tests
def exam(files):
    """The numbers of the tokens of an answer to an exam question."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(words(files.path))
    code = lambda x: tok('B\nAnswer: ' + x, add_special_tokens=False)['input_ids'][-3:]
    x = [code(a) for a in 'ABCD']
    assert all(y[:2] == x[0][:2] for y in x) and len({y[2] for y in x}) == 4
    return x[0][0], x[0][1], tuple(y[2] for y in x)


def words(path):
    return path + '/tokenizer-compat' if os.path.exists(path + '/tokenizer-compat') else path


def compare(first, second, X, Y, ids, names, T, marks):
    """Distance between the answers of two networks from their last states. Y may be a function for the scores of a text."""
    sums, right, letters = {}, [], torch.tensor(marks[2], device=dev)
    for r, name in enumerate(names):
        s = slice(r * T, (r + 1) * T)
        t = ids[s]
        p, q = ((Z(r) if callable(Z) else Z[s].to(dev).float() @ head.T).log_softmax(-1) for Z, head in ((X, first), (Y, second)))
        want = t[1:, None]
        v = [(p.exp() * (p - q)).sum(-1).mean(), -p[:-1].gather(1, want).mean(), -q[:-1].gather(1, want).mean(),
             (p.argmax(-1) == q.argmax(-1)).float().mean()]
        sums.setdefault(name, []).append([float(x) for x in v])
        if name == 'mmlu':
            at = 1 + ((t[:-2] == marks[0]) & (t[1:-1] == marks[1]) & torch.isin(t[2:], letters)).nonzero()[:, 0]
            right += [[(letters[x[i, letters].argmax()] == t[i + 1]).item() for x in (p, q)] for i in at.tolist()]
    sums['all'] = [x for n, v in sums.items() if n != 'mmlu' for x in v]
    for name, v in sums.items():
        kl, a, b, same = np.mean(v, 0)
        log(f'  {name:6s} KL {kl:.4f}  loss {a:.4f} -> {b:.4f}  same first choice {same:.3f}')
    if right:
        a, b = np.mean(right, 0)
        log(f'  mmlu   right answers {a:.3f} -> {b:.3f} of {len(right)} questions')


def texts(o):
    """The texts of another model with the tokens of this one."""
    from transformers import AutoTokenizer
    old, new = AutoTokenizer.from_pretrained(o.old), AutoTokenizer.from_pretrained(words(o.model))
    d, T = np.load(o.data), o.length

    def again(rows):
        text = old.batch_decode(rows, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        x = np.concatenate([np.array(y, 'i4') for y in new(text, add_special_tokens=False)['input_ids']])
        return x[:len(x) // T * T].reshape(-1, T)
    test, kinds = [], []
    for name in dict.fromkeys(d['names'].tolist()):
        test.append(again(d['test'][d['names'] == name]))
        kinds += [name] * len(test[-1])
    train = np.concatenate([again(d['train'][a:a + 64]) for a in range(0, len(d['train']), 64)])
    np.random.default_rng(3).shuffle(train)
    train = train[:len(train) // 16 * 16]
    log(f'{train.shape} {({n: kinds.count(n) for n in kinds})}')
    for r in (*train[:2], test[0][0], test[-1][0]):
        print(repr(new.decode(r[:120])))
    np.savez(o.out, train=train, test=np.concatenate(test), names=np.array(kinds))


def check(files, ids, names, layers=0, half=torch.bfloat16):
    net, start, T = Net(files.config, ids.shape[1]), time.time(), ids.shape[1]
    e = Grams(files)
    e = e.fetch(e.rows(ids)).flatten(2).flatten(0, 1)
    ids = torch.as_tensor(ids, device=dev).long().flatten()
    H = files(P + 'embed_tokens.weight')[ids][:, None].repeat(1, B, 1).to(half)
    for i, L in Loader(files, net, range(layers or net.count)):
        for s in chunks(len(ids), 8 * T):
            H[s] = net.layer(L, H[s].float(), e[s].to(dev).float() if L.K is not None else None).to(half)
        if i % 8 == 0 or i + 1 == net.count:
            log(f'layer {i}: {H.float().square().mean().sqrt():.3f}, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    end, head = Gate(files, P + 'hyper_connection_mixer.', False).cuda(), files('lm_head.weight').float()
    X = torch.cat([end(H[s].float())[0] for s in chunks(len(H), 1 << 14)])
    compare(head, head, X, X, ids, names, T, exam(files))


# ------------------------------------------------------------------------------------------------------ statistics
def statistics(files, ids, out, layers=0, batch=8):
    """Fisher information of the outputs of all products, moments of the inputs, orders of the dimensions."""
    net = Net(files.config, ids.shape[1])
    T, D, E, count = net.T, net.D, net.E, layers or net.count
    e = Grams(files)
    e = e.fetch(e.rows(ids)).flatten(2).flatten(0, 1).to(dev)
    ids = torch.as_tensor(ids, device=dev).long().flatten()
    N, S, start = len(ids), {}, time.time()
    parts = chunks(N, batch * T)
    states = [files(P + 'embed_tokens.weight')[ids][:, None].repeat(1, B, 1).bfloat16()]
    grams = lambda L, s: e[s].float() if L.K is not None else None
    for i, L in Loader(files, net, range(count)):
        z = {}

        def seen(k, x):
            if k[0] == 'x':
                z['z' + k[1]] = z.get('z' + k[1], 0) + x.square().sum(0) / N
                z['u' + k[1]] = z.get('u' + k[1], 0) + x.sum(0) / N
            return x
        h, x, w = (torch.cat(v) for v in zip(*[net.before(L, states[-1][s].float(), grams(L, s), seen) for s in parts]))
        states.append((h + net.mixture(x, L, *net.route(x @ L.R))[:, None] * w[..., None]).bfloat16())
        S.update({(k, i): v for k, v in z.items()})
        del h, x, w
        if i % 8 == 7:
            log(f'forward {i + 1}, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    end, table = Gate(files, P + 'hyper_connection_mixer.', False).cuda(), files('lm_head.weight').float()
    gen = torch.Generator(dev).manual_seed(0)
    G, wide, second, nll = torch.empty(N, B, D, device=dev), torch.zeros(len(table), device=dev), 0, 0.
    want, last, sums = torch.roll(ids.view(-1, T), -1, 1).flatten(), states.pop(), {}
    for s in chunks(N, 2048):
        h, keep = last[s].float().requires_grad_(), {}
        with torch.enable_grad():
            x, _ = end(h, lambda k, v: keep.setdefault(k, v))
        y = x.detach()
        second = second + y.T @ y
        lp = (y @ table.T).log_softmax(-1)
        nll -= lp.gather(1, want[s, None]).sum().item()
        p = lp.exp()
        wide += (p * (1 - p)).sum(0)
        got = torch.autograd.grad(x, [h, *keep.values()], p @ table - table[torch.multinomial(p, 1, generator=gen)[:, 0]])
        G[s] = got[0]
        for k, v in zip(keep, got[1:]):
            sums[k] = sums.get(k, 0) + v.square().sum(0) / N
    log(f'mean loss of the text {nll / N:.4f}')
    S['p'], S['head'], S['N'], S['end'] = wide / N, second / N, N, {k: v.cpu() for k, v in sums.items()}
    del table, last, lp, p, x, y, got, keep
    ins, outs = 0, 0
    for i, L in Loader(files, net, range(count - 1, -1, -1)):
        zero = lambda *n: torch.zeros(*n, device=dev)
        before = states.pop()
        z, w = (torch.cat(v) for v in zip(*[net.before(L, before[s].float(), grams(L, s))[1:] for s in parts]))
        idx, share = net.route(z @ L.R)
        # the experts, forwards and backwards. f: their result, gz, gw: gradients of their inputs and weights
        g, f, gz, gw = torch.einsum('nb,nbd->nd', w, G), torch.zeros_like(z), torch.zeros_like(z), zero(*share.shape)
        gm, gd, hid, uses, power = zero(E, 2 * net.hidden), zero(E, D), zero(E, net.hidden), zero(E), zero(E)
        for j, (row, slot) in enumerate(groups(idx, E)):
            if not len(row):
                continue
            M, W, v = L.m(j), L.d(j), share[row, slot][:, None]
            a, u = (z[row] @ M).unflatten(-1, (-1, 2, 16)).unbind(-2)
            x = (F.silu(a) * u).flatten(-2)
            hid[j] = x.square().sum(0)
            x, gr = x @ W, g[row]
            gw[row, slot] = (gr * x).sum(1)
            f.index_add_(0, row, x * v)
            uses[j], power[j], gd[j] = len(row), v.square().sum(), (v.square() * gr.square()).sum(0)
            back, up = (gr * v @ W.T).unflatten(-1, (-1, 16)), a.sigmoid()
            x = torch.stack([back * u * up * (1 + a * (1 - up)), back * F.silu(a)], -2).flatten(-3)
            gm[j] = x.square().sum(0)
            gz.index_add_(0, row, x @ M.T)
        sums = {}
        for s in parts:
            h, keep = before[s].float().requires_grad_(), {}
            with torch.enable_grad():
                # the result of the n-grams does not depend on h
                h1, x, v = net.before(L, h, grams(L, s), lambda k, x: x if k[0] == 'x' else keep.setdefault(
                    k, x if x.requires_grad else x.requires_grad_()))
                logits = x @ L.R
                shares = net.weights(logits, idx[s])
                h2 = h1 + f[s][:, None] * v[..., None]
            got = torch.autograd.grad([h2, x, shares], [h, logits, *keep.values()], [G[s], gz[s], gw[s]])
            G[s] = got[0]
            for k, v in zip(('gr', *keep), got[1:]):
                sums[k] = sums.get(k, 0) + v.square().sum(0) / N
            del got, h, h1, h2, x, logits, shares, keep, v
        s = sums | dict(gm=gm / N, gd=gd / N, uses=uses, power=power, hid=hid / uses.clamp(min=1)[:, None])
        S.update({(k, i): v for k, v in s.items()})
        # orders that bring small numbers together
        size = spread(S['z2', i], S['u2', i])
        a = L.A * fisher(s['ga']).sqrt() * spread(S['z1', i], S['u1', i])
        x = L.O * fisher(s['gx']).sqrt() * spread(S['z4', i], S['u4', i])
        ins, outs, hidden = ins + a.shape[1] * level(a, 1), outs + x.shape[0] * level(x, 0), []
        for j in range(E):
            m, d = L.m(j) * fisher(s['gm'][j]).sqrt() * size, L.d(j) * fisher(s['gd'][j]).sqrt() * s['hid'][j].sqrt()[:, None]
            hidden.append(nest(level(m, 0).unflatten(0, (-1, 2, 16)).sum(1).flatten(), level(d, 1), 16))
            ins, outs = ins + m.shape[1] * level(m, 1), outs + d.shape[0] * level(d, 0)
        S['hidden', i] = torch.stack(hidden)
        del z, g, f, gz, gw, before, w, a, x, m, d
        if i % 8 == 0:
            log(f'backward {i}, {time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    G = G.sum(1)
    S['emb'], S['resid'] = G.T @ G / N, nest(outs, ins, 32)
    torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in S.items()}, out)


# -------------------------------------------------------------------------------------------------------- compress
def run(files, S, train, test, names, o):
    net = Net(files.config, train.shape[1])
    T, D, E, count = net.T, net.D, net.E, o.layers or net.count
    both = np.concatenate([train, test])
    ids = torch.as_tensor(both, device=dev).long().flatten()
    N, Nt = len(ids), train.size
    out = Output(o.parts, o.copy) if o.parts else None
    f = lambda x: x.float().cpu().numpy()
    rate, start, step, resid = Report(), time.time(), o.step, S['resid'].to(dev)
    four = (torch.arange(B, device=dev)[:, None] * D + resid).flatten()
    half = torch.bfloat16
    # the n-grams of the texts, as they are and as the file will have them
    grams = Grams(files)
    scale, code = grams.scale.view(-1, 1), grams.code(o.book)
    et, es = grams.texts(both, code, o.book)
    log(f'n-grams rounded after {time.time() - start:.0f} s, sizes {scale.min():.4f} to {scale.max():.4f}')
    size4 = scale.repeat(1, UNIT).flatten().to(dev)

    store = lambda: pinned(N, B, D, dtype=half) if o.rows > 640 else torch.empty(N, B, D, dtype=half, device=dev)
    away = [pinned(E, *x, dtype=half) for x in ((D, 2 * net.hidden), (net.hidden, D))]
    X, Y = store(), store()  # teacher X, student Y
    table, head = files(P + 'embed_tokens.weight').float()[:, resid], files('lm_head.weight').float()[:, resid]
    likely = S['p'].to(dev).clamp(min=0) + o.floor
    whole = lambda k: S[k].to(dev)[resid][:, resid]
    first, second = Table(table, whole('emb'), likely, o), Table(head, whole('head'), likely, o)
    rate.add('t', first.bits, table.numel())
    rate.add('h', second.bits, table.numel())
    log(f'token tables: {rate}')
    near = first.table()
    for s in chunks(N, 1 << 16):
        X[s] = table[ids[s]][:, None].expand(-1, B, -1).to(half)
        Y[s] = near[ids[s]][:, None].expand(-1, B, -1).to(half)
    tables = head.cpu(), second.table().cpu()
    record = dict(input=f(first.a), table=second.parts(), first=first.parts(), book=f(code.book), theta=net.theta, config=files.config,
                  scale=f(scale), prime=grams.prime, begin=grams.first, factor=grams.factor, stop=grams.stop, layer=files.config['ple_layer_ids'][0] - 1,
                  note={k: v for k, v in vars(o).items() if k in ('step', 'dense', 'table', 'rows')})
    if out:
        with open(f'{o.parts}/whole.pickle', 'wb') as f_:
            pickle.dump(record, f_, 4)
        out.send('whole.pickle')
    out_scale = second.a
    del table, head, near, first, second
    CH, PART = chunks(Nt, 16 * T) + [slice(Nt + t.start, min(N, Nt + t.stop)) for t in chunks(N - Nt, 16 * T)], 1 << 15
    TR = [t for t in CH if t.start < Nt]
    way = lambda imp: .5 / imp.sqrt()
    room = lambda n=D: torch.empty(N, n, dtype=half, device=dev)
    up_ = lambda x: x.to(dev, non_blocking=True).float()

    def product(part, m, W0, imp, pull=None, dense=o.dense, same=False):
        """Fits and rounds a matrix [inputs, outputs]. imp: importance of the outputs. same: all inputs have one scale,
        and nothing is taken away from them."""
        xx, xy, mx, my = (x[None] for x in m.moments())
        W0, imp = W0[None], imp[None]
        size = ((xx @ W0) * W0).sum(1)
        unused = imp <= 0
        if unused.any():  # outputs that short texts do not use: the same relative error as the others
            imp = torch.where(unused, (imp * size)[~unused].median() / size.clamp(min=1e-6 * size.max()), imp)
        W, U = fit(xx, xy, W0, o.damp, pull or o.damp)
        a = dense * step * U.diagonal(dim1=1, dim2=2)
        if same:
            a = a.log().mean(1, keepdim=True).exp().expand_as(a).contiguous()
        p = Matrix(W, U, a, way(imp), o.lam, same)
        rate.add(part, p.bits.sum(), W0.numel())
        return p.center(mx, my, torch.zeros_like(mx) if same else None)

    def gate(g, k, s, last=False):
        """Rounds a gate. Returns its two matrices, the inputs of what follows and the shares, student and teacher."""
        m = Sums(*g.down.shape)
        for t in TR:
            m.add(g.flat(up_(Y[t])), g.flat(up_(X[t])) @ g.down)
        seen = s['down' + k] > 0
        imp = torch.where(seen, s['down' + k] + .1 * s['down' + k][seen].mean(), 0.)
        fd = product('g', m, g.down, imp)
        m = Sums(*g.up.shape)
        for t in TR:
            m.add(g.inner(fd(g.flat(up_(Y[t])))), g.inner(g.flat(up_(X[t])) @ g.down) @ g.up)
        fu = product('u', m, g.up, fisher(s['up' + k]), same=True)
        del m
        xs, xt = room(), room()
        ws, wt = (None, None) if last else (torch.empty(N, B, device=dev), torch.empty(N, B, device=dev))
        for t in CH:
            for Z, down, up, x, w in ((Y, fd, fu, xs, ws), (X, lambda v: v @ g.down, lambda v: v @ g.up, xt, wt)):
                n = g.flat(up_(Z[t]))
                y = down(n)
                x[t] = g.join(n, up(g.inner(y))).to(half)
                if not last:
                    w[t] = g.shares(y)
        return fd, fu, xs, xt, ws, wt

    def saved(p, scale=1.):
        """A matrix for the file, whose inputs have been multiplied with their scales before."""
        return parts_of(p, 0, scale)

    def front(g, fd, fu, a, zero):
        """The vectors and matrices of a gate. a, zero: the scales of the next inputs, and what is subtracted from them."""
        d = dict(down=saved(fd), up=(*saved(fu)[:2], saved(fu)[2] * f(fu.a[0, 0]), saved(fu)[3]), n=f(g.n * fd.a[0]), z=f(fd.zero[0] * fd.a[0]),
                 w=f((g.n.view(B, -1) / B * a).flatten()))
        return d | ({} if zero is None else dict(s=f(zero * a)))

    for i, L in Loader(files, net, range(count)):
        tick, laps, before = time.time(), [], [time.time()]

        def lap(name):
            torch.cuda.synchronize()
            laps.append(f'{name} {time.time() - before[0]:.0f}')
            before[0] = time.time()
        torch.cuda.reset_peak_memory_stats()
        s = {k[0]: v.to(dev) for k, v in S.items() if isinstance(k, tuple) and k[1] == i}
        s['gx'], s['gd'], s['hid'] = s['gx'][resid], s['gd'][:, resid], s['hid'].gather(1, s['hidden'])
        back = pairs(torch.arange(net.hidden, device=dev)).argsort()
        s['gm'] = s['gm'].gather(1, back[pairs(s['hidden'])])
        s['up1'], s['up2'] = s['up1'][four], s['up2'][four]
        L.reorder(resid, s['hidden'])
        L.away(*away)
        record = {}
        lap('load')
        if L.K is not None:
            L.K = L.K * size4[:, None]  # the rows of the table with their usual size
            eT = lambda t: et[t].to(dev).float() / size4
            eS = lambda t: code.decode(es[t]).flatten(1)
            m = Sums(*L.K.shape)
            for t in TR:
                m.add(eS(t), eT(t) @ L.K)
            s['gk'] = torch.cat([s['gk'][:B * D][four], s['gk'][B * D:][resid]])
            fk = product('k', m, L.K, fisher(s['gk']), same=True)
            for t in CH:
                X[t] = net.lexical(up_(X[t]), eT(t) @ L.K, L).to(half)
                Y[t] = net.lexical(up_(Y[t]), fk(eS(t)), L).to(half)
            q, kind, c, b = saved(fk)
            record.update(gram=(q, kind, c * f(fk.a[0, 0]), b), pg=f(L.pg.flatten()), pc=f((L.pc[:, 0] * L.pn.flatten()[:, None]).T))
            del m, et, es
            lap('grams')
        fd, fu, xs, xt, ws, wt = gate(L.first, '1', s)
        lap('gate')
        m = Sums(*L.A.shape)
        for t in TR:
            m.add(xs[t].float(), xt[t].float() @ L.A + L.shift)
        seen = s['ga'] > 0
        fa = product('a', m, L.A, torch.where(seen, s['ga'] + .1 * s['ga'][seen].mean(), 0.))
        lap('a')
        # towards the states of the teacher
        m, os_, size = Sums(*L.O.shape), room(L.O.shape[0]), torch.empty(N, device=dev)
        for t in CH:
            want = up_(X[t]) + (net.inside(xt[t].float() @ L.A + L.shift, L) @ L.O)[:, None] * wt[t][..., None]
            X[t], size[t] = want.to(half), want.square().mean((1, 2))
            x = net.inside(fa(xs[t].float()), L)
            os_[t] = x.to(half)
            if t.start < Nt:
                p = ws[t].square().sum(1)
                left = torch.einsum('nb,nbd->nd', ws[t], want - up_(Y[t])) / (p + 1e-3 * p.mean())[:, None]
                m.add(x, left, p / p.mean() * (size[t].mean() / size[t]))
        fx = product('o', m, L.O, fisher(s['gx']), o.pull)
        for t in CH:
            Y[t] = (up_(Y[t]) + fx(os_[t].float())[:, None] * ws[t][..., None]).to(half)
        del m, os_, xs, xt
        record.update({k + '1': v for k, v in front(L.first, fd, fu, fa.a[0], fa.zero[0]).items()})
        a = fx.a[0] * L.norm.repeat(net.VH) if L.linear else fx.a[0]
        record.update(main=saved(fa), out=saved(fx), ao=f(a), zo=f(fx.zero[0] * fx.a[0]))
        if L.linear:
            record.update(conv=f(L.conv[:, 0].T), rate=f(L.rate))
        else:
            many = lambda v: f(v).reshape(1, -1).repeat(net.G, 0)
            record.update(nq=many(L.qn), nk=many(L.kn), iq=f(L.iq), ik=f(L.ik), cache=np.full((net.G, 2 * net.HD // 64, 16), 8, 'u1'))
        lap('inside')
        fd, fu, zs, zt, ws, wt = gate(L.second, '2', s)
        lap('gate')
        # routes
        m = Sums(D, L.R.shape[1])
        for t in TR:
            m.add(zs[t].float(), zt[t].float() @ L.R)
        base, xy, mean, my = m.moments()
        W, U = fit(base[None], xy[None], L.R[None], o.damp, o.damp)
        common = step * U.diagonal(dim1=1, dim2=2)  # the scales of the inputs, the same for all experts
        fr = Matrix(W, U, common, o.router * way(fisher(s['gr']))[None], o.lam, True).center(mean[None], my[None])
        rate.add('r', fr.bits.sum(), L.R.numel())
        idx, share = net.route(torch.cat([fr(zs[t].float()) for t in CH]))
        ix, sx = net.route(torch.cat([zt[t].float() @ L.R for t in CH]))
        agree = (idx[Nt:, :net.top, None] == ix[Nt:, None, :net.top]).any(2).float().mean().item()
        rows, trows = groups(idx, E), groups(ix, E)
        uses = torch.tensor([(r < Nt).sum().item() for r, _ in rows], device=dev).float()
        h, w = net.hidden, 2 * net.hidden
        # importance of the columns: given that the expert is used, times how often that is
        ns, power, gm = s['uses'], s['power'], s['gm'] * S['N']
        x = gm[:-1].view(E - 1, -1, 2, 16)
        typical = (x.sum((0, 1, 3)) / ns[:-1].sum() / h)[None, :, None].expand(h // 16, 2, 16).flatten()
        often = (uses / Nt).clamp(min=1 / Nt)
        cm = way(fisher((gm + 64 * typical) / (ns[:, None] + 64)) * often[:, None])
        gd = s['gd'] * S['N']
        per = torch.where(ns > 0, power / ns.clamp(min=1), power[:-1].sum() / ns[:-1].sum())
        cd = way(fisher(gd[:-1].sum(0) / power[:-1].sum()) * (per * often)[:, None])
        cd[-1] = way(fisher(gd[-1] / ns[-1]))
        cm[-1], cd[-1] = (o.dense * x for x in (cm[-1], cd[-1]))
        del gm, gd, x
        # weights of the tokens: the force of the results of the experts in the states, relative to the size of these
        force = ws.square().sum(1)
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
                    v = gated(y) @ W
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
        left = fs  # takes its place
        for t in CH:
            want = up_(X[t]) + ft[t].float()[:, None] * wt[t][..., None]
            X[t], size[t] = want.to(half), want.square().mean((1, 2))
            p = force[t]
            y = torch.einsum('nb,nbd->nd', ws[t], want - up_(Y[t]))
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
                    v, k = gated(mm(zs[r].float(), e - part.start)), r < Nt
                    hs[-1].append(v if e < E - 1 else None)
                    y = gated(zt[r[k]].float() @ M)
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
                    v = gated(mm(zs[r].float(), j)) if v is None else v
                    got.index_add_(0, r, (p(v, j) * g[:, None]).to(half))
                if out:
                    up = torch.ones(w, device=dev).view(-1, 2, 16)
                    up[:, 1] = p.a[j].view(-1, 16)  # the scales of the hidden units go into one of their two factors
                    blobs[e] = parts_of(mm, j, up.flatten()), parts_of(p, j), f(p.zero[j] * p.a[j])
            del W, U, xx, xy, p, hs, mm, sums
        for k, x, n in (('m', bits_m, w * D), ('d', bits_d, h * D)):
            rate.add(k, x[:-1].sum(), (E - 1) * n)
            rate.add(k + '*', (x * uses)[:-1].sum() / uses[:-1].sum(), n)
            rate.add('s', x[-1], n)
        lap('d')
        for t in CH:
            Y[t] = (up_(Y[t]) + got[t].float()[:, None] * ws[t][..., None]).to(half)
        if out:
            record.update({k + '2': v for k, v in front(L.second, fd, fu, common[0], mean).items()})
            record.update(router=saved(fr), often=f(s['uses'] / S['N']))
            out.layer(i, record, blobs)
        del got, left, zs, zt, rows, trows, base, blobs, ws, wt
        lap('end')
        if i % o.every == 0 or i + 1 == count:
            d = torch.cat([(up_(Y[t]) - up_(X[t])).square().sum((1, 2)) / up_(X[t]).square().sum((1, 2)) for t in CH])
            d = d.view(-1, T).mean(1)
            d, new = d[:len(train)], d[len(train):]
            asks = torch.tensor([x == 'mmlu' for x in names], device=dev)
            log(f'layer {i}: {rate} | error {d.mean():.4f} new text {new[~asks].mean():.4f} exam '
                f'{new[asks].mean():.4f} same experts {agree:.3f} | {time.time() - tick:.0f} s ({", ".join(laps)}), '
                f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
    if count == net.count:
        end = Gate(files, P + 'hyper_connection_mixer.', False).cuda()
        end.reorder(four)
        s = {k + '0': v.to(dev) for k, v in S['end'].items()}
        s['up0'] = s['up0'][four]
        fd, fu, xs, xt, _, _ = gate(end, '0', s, True)
        if out:
            out.last.result()
            with open(f'{o.parts}/last.pickle', 'wb') as f_:
                pickle.dump(front(end, fd, fu, out_scale, None), f_, 4)
            out.send('last.pickle')
        bits, weights = rate.total()
        log(f'{bits / 8e9:.3f} GB for {weights / 1e9:.2f} billion weights, {bits / weights:.3f} bits for each, {time.time() - start:.0f} s')
        if o.keep:
            torch.save(dict(ids=ids[Nt:].cpu(), names=[str(n) for n in names], length=T, order=resid.cpu(), original=xt[Nt:].cpu(),
                            file=xs[Nt:].cpu()), o.keep)
        compare(*[x.to(dev) for x in tables], xt[Nt:], xs[Nt:], ids[Nt:], names, T, exam(files))
    if out:
        out.finish()
        log(f'{o.parts} is complete')


def grams(files, o):
    """All rows of the table with the book of the run, 24 bytes each, in the file grams.bin."""
    g, start = Grams(files), time.time()
    code = g.code(o.book)
    pool, step, error, size = concurrent.futures.ThreadPoolExecutor(1), 1 << 21, 0., 0.
    parts = chunks(g.total, step)
    with open(f'{o.parts}/grams.bin', 'wb') as f:
        wait = pool.submit(g.read, 0, parts[0].stop)
        for k, t in enumerate(parts):
            x = wait.result()
            if k + 1 < len(parts):
                wait = pool.submit(g.read, parts[k + 1].start, parts[k + 1].stop)
            x = (x.float() / g.scales(len(x), t.start)).to(dev)
            y = torch.cat([code.encode(v) for v in x.split(1 << 15)])
            if k % 8 == 0:
                v = code.decode(y[:1 << 16])
                error, size = error + (v - x[:1 << 16]).square().sum().item(), size + x[:1 << 16].square().sum().item()
            f.write(y.cpu().numpy().tobytes())
            if k % 16 == 0:
                log(f'{t.stop / 1e6:.0f} of {g.total / 1e6:.0f} million rows, error {error / size:.4f}, {time.time() - start:.0f} s')
    log(f'n-grams: {g.total * 24 / 1e9:.2f} GB, error {error / size:.4f}, {time.time() - start:.0f} s')


def join(o):
    """Writes the file from the finished layers."""
    from zerodram.large import speeds, write_large
    from zerodram.text import from_json
    start, load = time.time(), lambda k: pickle.load(open(f'{o.parts}/{k}.pickle', 'rb'))
    m, last = load('whole'), load('last')
    c, count, layers, often = m['config'], len([x for x in os.listdir(o.parts) if x.endswith('.npy')]), [], []
    for i in range(count):
        x = load(i)
        half = [x[k + n] for n in '12' for k in 'nzws'] + [x['ao'], x['zo']]
        half += [x[k] for k in (('nq', 'nk', 'iq', 'ik') if 'nq' in x else ('conv', 'rate'))] + [x[k] for k in ('pg', 'pc') if k in x]
        layers.append(dict(looks=int('nq' in x), half=half, m=[x.get(k) for k in (
            'gram', 'down1', 'up1', 'main', 'out', 'down2', 'up2', 'router')]))
        often.append(x['often'])
    rows = np.memmap(f'{o.parts}/grams.bin', 'u1', 'r').reshape(-1, UNIT // Code.COUNT * Code.STEP // 8)
    grams = {k: m[k] for k in ('stop', 'factor', 'prime', 'begin', 'book')}
    grams.update(place=m['layer'], count=Code.COUNT, step=Code.STEP, window=Code.WINDOW, rows=lambda a, b: rows[a:b])
    m.update(kv=c['num_key_value_heads'], heads=c['num_attention_heads'], head=c['head_dim'], hidden=c['moe_intermediate_size'],
             eps=1e-6, top=c['num_experts_per_tok'], count=c['num_experts'], share=o.share, often=np.stack(often), layers=layers,
             speed=speeds(m['theta'], BLOCK), norm=last['w'],
             hybrid=dict(rank=c['hc_lowrank'], keys=c['linear_num_key_heads'], asks=c['indexer_n_heads'],
                         twins=c['linear_num_value_heads'] // c['linear_num_key_heads'], reach=c['indexer_budget'] // c['indexer_compress_ratio'],
                         last=[last[k] for k in ('down', 'up', 'n', 'z')], grams=grams))

    def experts():
        for i in range(count):
            with open(f'{o.parts}/{i}.experts', 'rb') as f:
                yield from (f.read(n) for n in np.load(f'{o.parts}/{i}.npy'))
    note = dict(kind='large', source=o.name or os.path.basename(o.model), license=o.license, origin=o.origin,
                changes='weights rounded and fitted anew', options=m['note'])
    size = write_large(o.out, m, experts(), o.positions, from_json(f'{words(o.model)}/tokenizer.json'), note, os.cpu_count())
    log(f'{o.out}: {size / 1e9:.2f} GB, {time.time() - start:.0f} s')


def against(files, o):
    """What the engine answers with the finished file, against the original."""
    k = torch.load(o.keep)
    T, names = k['length'], k['names'][:o.most or None]
    ids = k['ids'][:len(names) * T].to(dev)
    scores = compress.engine(o.file, ids.view(-1, T).cpu().numpy(), o.skip)
    compare(files('lm_head.weight').float()[:, k['order'].to(dev)], None, k['original'], scores, ids, names, T, exam(files))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('what', choices=['texts', 'check', 'statistics', 'run', 'grams', 'join', 'compare'])
    p.add_argument('model', help='folder of the original')
    p.add_argument('--data', help='texts of texts.py')
    p.add_argument('--old', help='texts: folder with the tokenizer of these texts')
    p.add_argument('--length', type=int, default=1024, help='tokens of a text')
    p.add_argument('--tests', type=int, default=4, help='texts of every kind for the test')
    p.add_argument('--exam', type=int, default=48, help='texts with exam questions for the test')
    p.add_argument('--after', type=int, default=0, help='the test takes other texts than the first ones of every kind, and '
                                                        'leaves out six times as many exam texts')
    p.add_argument('--layers', type=int, default=0, help='stop after so many layers')
    p.add_argument('--statistics', help='file of the statistics')
    p.add_argument('--rows', type=int, default=1024, help='sample texts, a multiple of 16. 64 are enough for the statistics')
    p.add_argument('--parts', help='folder for finished layers')
    p.add_argument('--copy', help='another folder that gets a copy of every finished layer at once')
    p.add_argument('--book', help='file for the numbers that the codes of n-grams stand for: run and grams need the same')
    p.add_argument('--step', type=float, default=3e-6, help='harm that a rounding may do. Less makes a larger file')
    p.add_argument('--dense', type=float, default=1., help='times the step for the weights that every token needs')
    p.add_argument('--table', type=float, default=5e-6, help='step of the token tables')
    p.add_argument('--floor', type=float, default=4e-6, help='least importance of a token')
    p.add_argument('--router', type=float, default=.125, help='times the step for the outputs of the router')
    p.add_argument('--lam', type=float, default=.5, help='price of a bit in steps^2')
    p.add_argument('--damp', type=float, default=.1, help='pull to the original weights, and noise on the inputs')
    p.add_argument('--pull', type=float, default=.3, help='the same for what goes into the residual stream')
    p.add_argument('--prior', type=float, default=1024, help='usual tokens that count for every expert, too')
    p.add_argument('--correct', type=float, default=1, help='share of the earlier errors that a layer corrects')
    p.add_argument('--group', type=int, default=32, help='experts at the same time')
    p.add_argument('--every', type=int, default=1, help='layers between tests')
    p.add_argument('--keep', help='the last states of the test texts, written by run')
    p.add_argument('--out', help='the file')
    p.add_argument('--share', type=float, default=.07, help='join: experts with a smaller part in a result are left out')
    p.add_argument('--positions', type=int, default=65536, help='join: longest conversation')
    p.add_argument('--name')
    p.add_argument('--license', default='Apache-2.0')
    p.add_argument('--origin', default='')
    p.add_argument('--file', help='compare: the file')
    p.add_argument('--most', type=int, default=0, help='compare: only so many texts')
    p.add_argument('--skip', type=float, default=0, help='compare: the engine leaves out experts with a smaller part')
    p.add_argument('--full', type=int, default=0, help='check: 1: states in FP32, 2: all products in FP32, too')
    o = p.parse_args()
    if o.what == 'texts':
        return texts(o)
    if o.what == 'join':
        return join(o)
    torch.backends.cuda.matmul.allow_tf32 = o.full < 2
    files = Files(o.model)
    if o.what == 'grams':
        return grams(files, o)
    if o.what == 'compare':
        return against(files, o)
    data = np.load(o.data)
    names = data['names']
    place = [list(names[:i]).count(x) - (6 * o.after if x == 'mmlu' else o.after) for i, x in enumerate(names)]
    pick = [i for i, x in enumerate(names) if 0 <= place[i] < (o.exam if x == 'mmlu' else o.tests)]
    test, names = data['test'][pick, :o.length], names[pick]
    if o.what == 'check':
        return check(files, test, names, o.layers, torch.float32 if o.full else torch.bfloat16)
    train = data['train'][:, :o.length]
    if o.what == 'statistics':
        return statistics(files, train[-o.rows:], o.statistics, o.layers)
    log(' '.join(f'{k}={v}' for k, v in vars(o).items()))
    run(files, torch.load(o.statistics, mmap=True), train[:o.rows], test, names, o)


if __name__ == '__main__':
    main()
