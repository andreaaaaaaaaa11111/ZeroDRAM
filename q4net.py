"""The text part of Qwen4-35B-A3B, layer by layer on a GPU, with changes to some of its numbers.

    q4net.py MODEL TEXTS.npz OLD_TOKENIZER [--rows 4] [--exam 48] VARIANT ...

VARIANT: a list of changes separated by commas, such as table=.3 (error of the n-gram table, relative to its energy),
share=.07 (experts with less are left out), half=1 (states of the recurrent layers with 16 bits), experts=.05 and
dense=.01 (error of these matrices, relative to the energy of each of their rows). The first pass is always the original."""
import argparse
import concurrent.futures
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
P = 'model.language_model.'
MASK = (1 << 64) - 1


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Files:
    def __init__(self, path):
        self.path, self.handles = path, {}
        c = json.load(open(f'{path}/config.json'))
        self.config = c.get('text_config', c)
        self.where = json.load(open(f'{path}/model.safetensors.index.json'))['weight_map']

    def __call__(self, name, where='cpu'):
        f = self.where[name]
        if f not in self.handles:
            self.handles[f] = safe_open(f'{self.path}/{f}', 'pt', device='cpu')
        return self.handles[f].get_tensor(name).to(where)


# ---------------------------------------------------------------------------------------------------------- n-grams
def split(v):
    v = (v + 0x9E3779B97F4A7C15) & MASK
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK
    return v ^ (v >> 31)


class Grams:
    """The rows of the n-gram table that belong to texts."""

    def __init__(self, c):
        self.eos = c['eos_token_id'][0] if isinstance(c['eos_token_id'], list) else c['eos_token_id']
        n, half = c['ngram_size'], ((1 << 63) - 1) // c['vocab_size'] // 2
        self.factor = [2 * (split((c.get('seed', 1234) + 0x9E3779B97F4A7C15 * (i + 1)) & MASK) % half) + 1 for i in range(n)]
        self.each = c['heads_per_ngram']
        self.prime, self.first, x = [], [], c['ngram_vocab_size_base'] - 1
        while len(self.prime) < (n - 1) * self.each:
            x += 1
            if x == 2 or x > 2 and x % 2 and all(x % d for d in range(3, math.isqrt(x) + 1, 2)):
                self.first.append(sum(self.prime))
                self.prime.append(x)

    def rows(self, ids):
        """ids [texts, tokens] -> rows of the table [texts, tokens, heads]."""
        ids = np.asarray(ids).astype('i8')
        one = np.concatenate([np.full((len(ids), 1), self.eos), ids[:, :-1]], 1)
        two = np.concatenate([np.full((len(ids), 1), self.eos), one[:, :-1]], 1)
        two = np.where(one == self.eos, self.eos, two)
        mixed = ids * self.factor[0] ^ one * self.factor[1]
        out = []
        for h, (p, a) in enumerate(zip(self.prime, self.first)):
            if h == self.each:
                mixed = mixed ^ two * self.factor[2]
            out.append(mixed % p + a)
        return np.stack(out, -1)


def fetch(files, rows):
    """Rows of the table [.., 128]."""
    name = P + 'layers.1.ple.ple_embedding.ngram_embedding.shard_{}.weight'
    flat = torch.as_tensor(rows).flatten()
    some = files(name.format(0))
    each, out = len(some), torch.empty(len(flat), some.shape[1], dtype=some.dtype)
    order = flat.argsort()
    shard = flat[order] // each
    ends = torch.bincount(shard, minlength=sum('ngram_embedding.shard_' in k for k in files.where)).cumsum(0).tolist()

    def one(i):
        a, b = ends[i - 1] if i else 0, ends[i]
        if b > a:
            o = order[a:b]
            out[o] = files(name.format(i))[flat[o] % each]
    files(name.format(0))
    for i in range(len(ends)):  # opens the files before the threads
        files.where[name.format(i)] in files.handles or files(name.format(i))
    list(concurrent.futures.ThreadPoolExecutor(16).map(one, range(len(ends))))
    return out.view(*rows.shape, -1)


# ----------------------------------------------------------------------------------------------------------- layers
class Layer:
    def __init__(self, files, i):
        p = f'{P}layers.{i}.'
        self.t = {k[len(p):].removesuffix('.weight'): files(k) for k in files.where if k.startswith(p) and 'ngram' not in k}
        self.linear = files.config['layer_types'][i] == 'linear_attention'

    def cuda(self):
        self.t = {k: v.to(dev) if 'experts' in k else v.to(dev).float() for k, v in self.t.items()}
        return self

    def __getitem__(self, k):
        return self.t[k]


def loader(files, count):
    pool = concurrent.futures.ThreadPoolExecutor(1)
    wait = pool.submit(Layer, files, 0)
    for i in range(count):
        l = wait.result().cuda()
        wait = pool.submit(Layer, files, i + 1) if i + 1 < count else None
        yield i, l
        del l


def chunks(n, size):
    return [slice(a, min(n, a + size)) for a in range(0, n, size)]


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def half(x, on):
    return x.half().float() if on else x


class Net:
    def __init__(self, c, T):
        self.c, self.T, self.D, self.B = c, T, c['hidden_size'], c['hc_count']
        n = int(c['head_dim'] * c['partial_rotary_factor'])
        theta = c['rope_parameters']['rope_theta']
        turn = torch.arange(T, device=dev)[:, None] / theta**(torch.arange(0, n, 2, device=dev) / n)
        self.cos, self.sin = turn.cos(), turn.sin()

    def mix(self, t, name, H, inject=True):
        """H [N, branches, D] -> the input of a block [N, D] and what of its output goes into each branch."""
        n = rms(H) * (1 + t[name + 'hc_norm'].view(self.B, -1))
        flat = n.flatten(1)
        m = torch.sigmoid(F.silu(flat @ t[name + 'input_mix_weight_down'].T / self.B) @ t[name + 'input_mix_weight_up'].T)
        x = (m.view_as(n) * n).mean(1)
        return x, 2 * torch.sigmoid(flat @ t[name + 'block_inject_weight'].T / self.B) if inject else None

    def rope(self, x):
        """x [.., T, heads, dimensions]."""
        n = self.cos.shape[1]
        a, b, rest = x[..., :n], x[..., n:2 * n], x[..., 2 * n:]
        c, s = self.cos[:, None], self.sin[:, None]
        return torch.cat([a * c - b * s, b * c + a * s, rest], -1)

    def recurrent(self, t, x, v={}):
        """Gated DeltaNet. x [texts, T, D]."""
        c, B, T, R = self.c, len(x), self.T, int(v.get('block', 64))
        KH, VH, KD, VD = (c['linear_' + k] for k in ('num_key_heads', 'num_value_heads', 'key_head_dim', 'value_head_dim'))
        bits = int(v.get('half', 0))  # 1 what the convolution gets, 2 keys, 4 new values, 8 states
        u = half(x @ t['linear_attn.in_proj_qkv'].T, bits & 1).transpose(1, 2)
        w = t['linear_attn.conv1d']
        u = F.silu(F.conv1d(F.pad(u, (w.shape[-1] - 1, 0)), w, groups=len(w))).transpose(1, 2)
        q, k, val = u.split([KH * KD, KH * KD, VH * VD], -1)
        unit = lambda a: a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6)
        s = VH // KH
        q = (unit(q.view(B, T, KH, KD)) / KD**.5).transpose(1, 2)
        k = half(unit(k.view(B, T, KH, KD)), bits & 2).transpose(1, 2)
        val = val.view(B, T, VH, VD).transpose(1, 2)
        beta = torch.sigmoid(x @ t['linear_attn.in_proj_b'].T).transpose(1, 2)
        g = (-t['linear_attn.A_log'].exp() * F.softplus(x @ t['linear_attn.in_proj_a'].T + t['linear_attn.dt_bias'])).transpose(1, 2)
        S, out = torch.zeros(B, VH, KD, VD, device=x.device), torch.empty_like(val)
        eye = torch.eye(R, device=x.device)
        for a in range(0, T, R):
            z = slice(a, a + R)
            K, Q = k[:, :, z], q[:, :, z]
            cum = g[:, :, z].cumsum(-1)
            decay = (cum[..., :, None] - cum[..., None, :]).tril().exp().tril()
            many = lambda m: m.repeat_interleave(s, 1)
            e, b = cum.exp()[..., None], beta[:, :, z, None]
            L = b * (many(K @ K.mT) * decay).tril(-1)
            K, qk, Q = many(K), many(Q @ K.mT), many(Q)
            d = torch.linalg.solve_triangular(eye + L, b * (val[:, :, z] - e * (K @ S)), upper=False, unitriangular=True)
            d = half(d, bits & 4)
            out[:, :, z] = e * (Q @ S) + (qk * decay) @ d
            last = cum[..., -1:, None]
            S = half(last.exp() * S + (K * (last - cum[..., None]).exp()).mT @ d, bits & 8)
        y = rms(out.transpose(1, 2)) * t['linear_attn.norm'] * torch.sigmoid((x @ t['linear_attn.in_proj_z'].T).view(B, T, VH, VD))
        return y.flatten(2) @ t['linear_attn.out_proj'].T

    def attention(self, t, x):
        """All positions take part, which is right for texts of up to 2,051 tokens."""
        c, B, T = self.c, len(x), self.T
        H, G, HD = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        q, gate = (x @ t['self_attn.q_proj'].T).view(B, T, H, 2, HD).unbind(-2)
        k, v = ((x @ t[f'self_attn.{n}_proj'].T).view(B, T, G, HD) for n in 'kv')
        q = self.rope(rms(q) * (1 + t['self_attn.q_norm'])).transpose(1, 2)
        k = self.rope(rms(k) * (1 + t['self_attn.k_norm'])).transpose(1, 2).repeat_interleave(H // G, 1)
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2).repeat_interleave(H // G, 1), is_causal=True)
        return (y.transpose(1, 2) * torch.sigmoid(gate)).flatten(2) @ t['self_attn.o_proj'].T

    def experts(self, t, x, share=0):
        score, idx = (x @ t['mlp.gate'].T).topk(self.c['num_experts_per_tok'], -1)
        p = score.softmax(-1)
        if share:
            idx = idx.masked_fill(p < share, len(t['mlp.experts.down_proj']))
            self.used = getattr(self, 'used', 0) + float((p >= share).sum(-1).float().mean())
            self.times = getattr(self, 'times', 0) + 1
        y = F.silu(x @ t['mlp.shared_expert.gate_proj'].T) * (x @ t['mlp.shared_expert.up_proj'].T)
        y = y @ t['mlp.shared_expert.down_proj'].T * torch.sigmoid(x @ t['mlp.shared_expert_gate'].T)
        flat = idx.flatten()
        order, top = flat.argsort(stable=True), idx.shape[1]
        ends, a = torch.bincount(flat, minlength=len(t['mlp.experts.down_proj'])).cumsum(0).tolist(), 0
        for e in range(len(t['mlp.experts.down_proj'])):
            o, a = order[a:ends[e]], ends[e]
            if len(o):
                r = o // top
                g, u = (x[r] @ t['mlp.experts.gate_up_proj'][e].float().T).chunk(2, -1)
                y.index_add_(0, r, F.silu(g) * u @ t['mlp.experts.down_proj'][e].float().T * p[r, o % top, None])
        return y

    def lexical(self, t, H, e):
        """What the n-grams add. H [N, branches, D], e [N, 2048]."""
        shape = lambda name: 1 + t['ple.' + name].view(self.B, -1)
        key = rms((e @ t['ple.key_proj'].T).view_as(H)) * shape('norm_key')
        g = (key * rms(H) * shape('norm_query')).sum(-1, keepdim=True) / self.D**.5
        g = torch.sigmoid(g.abs().clamp(min=1e-6).sqrt() * g.sign())
        y = g * (e @ t['ple.value_proj'].T)[:, None]
        u = (rms(y) * shape('norm_conv')).view(-1, self.T, self.B * self.D).transpose(1, 2)
        w, far = t['ple.conv1d'], self.c['ngram_size']
        u = F.silu(F.conv1d(F.pad(u, ((w.shape[-1] - 1) * far, 0)), w, groups=len(w), dilation=far))
        return y + u.transpose(1, 2).reshape_as(y)

    def layer(self, i, t, H, e=None, v={}):
        """H [texts, T, branches, D] is changed. e: rows of the n-gram table."""
        for r in chunks(len(H), 8):
            h = H[r].flatten(0, 1).float()
            if e is not None:
                h = h + self.lexical(t, h, e[r].flatten(0, 1).flatten(1).to(dev).float())
            x, inj = self.mix(t, 'attn_hyper_connection.', h)
            x = x.view(-1, self.T, self.D)
            y = self.recurrent(t, x, v) if t.linear else self.attention(t, x)
            h += y.reshape(-1, 1, self.D) * inj[..., None]
            x, inj = self.mix(t, 'mlp_hyper_connection.', h)
            h += self.experts(t, x, v.get('share', 0))[:, None] * inj[..., None]
            H[r] = h.view_as(H[r]).to(H.dtype)

    def end(self, t, H):
        return torch.cat([self.mix(t, 'hyper_connection_mixer.', H[r].flatten(0, 1).float(), False)[0]
                          for r in chunks(len(H), 8)]).view(*H.shape[:2], self.D)


def blurred(e, error, seed=0):
    """What a good rounding with this relative error returns."""
    r = torch.Generator().manual_seed(seed)
    size = e.square().mean().sqrt()
    return e * (1 - error) + (error * (1 - error))**.5 * size * torch.randn(e.shape, generator=r)


class Spoiled:
    """A layer with errors in its matrices."""

    def __init__(self, layer, v, seed):
        self.linear, self.t = layer.linear, dict(layer.t)
        r = torch.Generator(dev).manual_seed(seed)
        for k, x in layer.t.items():
            error = v.get('experts' if 'mlp.experts' in k else 'dense', 0)
            if error and x.ndim > 1 and x.shape[-1] > 16 and 'conv' not in k:
                y = x.float()
                size = y.square().mean(-1, keepdim=True).sqrt()
                y = y * (1 - error) + (error * (1 - error))**.5 * size * torch.randn(y.shape, generator=r, device=dev)
                self.t[k] = y.to(x.dtype)

    def __getitem__(self, k):
        return self.t[k]


def compare(head, X, Y, ids, names, exam):
    sums, right = {}, []
    word, colon, letters = exam
    letters = torch.tensor(letters, device=dev)
    for r, name in enumerate(names):
        t = torch.as_tensor(ids[r], device=dev).long()
        p, q = ((Z[r].float() @ head.T).log_softmax(-1) for Z in (X, Y))
        want = t[1:, None]
        v = [(p.exp() * (p - q)).sum(-1).mean(), -p[:-1].gather(1, want).mean(), -q[:-1].gather(1, want).mean(),
             (p.argmax(-1) == q.argmax(-1)).float().mean()]
        sums.setdefault(name, []).append([float(x) for x in v])
        if name == 'mmlu':
            at = 1 + ((t[:-2] == word) & (t[1:-1] == colon) & torch.isin(t[2:], letters)).nonzero()[:, 0]
            right += [[(letters[x[i, letters].argmax()] == t[i + 1]).item() for x in (p, q)] for i in at.tolist()]
    sums['all'] = [x for n, v in sums.items() if n != 'mmlu' for x in v]
    line = ' '.join(f'{n} {np.mean(v, 0)[0]:.4f}' for n, v in sums.items())
    _, a, b, same = np.mean(sums['all'], 0)
    line += f' | loss {a:.4f} -> {b:.4f} same {same:.3f}'
    if right:
        a, b = np.mean(right, 0)
        line += f' | right {a:.3f} -> {b:.3f} of {len(right)}'
    return line


def retell(path, old, new, T):
    """The test texts with the numbers of another tokenizer, rows of T tokens."""
    from transformers import AutoTokenizer
    a, b = (AutoTokenizer.from_pretrained(x) for x in (old, new))
    d, rows, names = np.load(path), [], []
    for name in dict.fromkeys(d['names'].tolist()):
        ids = []
        for r in d['test'][d['names'] == name]:
            ids += b(a.decode(r), add_special_tokens=False)['input_ids']
        n = len(ids) // T
        rows.append(np.array(ids[:n * T]).reshape(n, T))
        names += [name] * n
    x = b('Answer: A', add_special_tokens=False)['input_ids']
    exam = x[0], x[1], tuple(b(' ' + c, add_special_tokens=False)['input_ids'][0] for c in 'ABCD')
    assert len(x) == 3 and x[2] == exam[2][0], x
    return np.concatenate(rows), np.array(names), exam


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('texts')
    p.add_argument('old')
    p.add_argument('variant', nargs='*')
    p.add_argument('--rows', type=int, default=4)
    p.add_argument('--exam', type=int, default=48)
    p.add_argument('--length', type=int, default=1024)
    o = p.parse_args()
    files = Files(o.model)
    c = files.config
    words = o.model + '/tokenizer-compat'
    ids, names, exam = retell(o.texts, o.old, words if os.path.exists(words) else o.model, o.length)
    pick = [i for i, x in enumerate(names) if list(names[:i]).count(x) < (o.exam if x == 'mmlu' else o.rows)]
    ids, names = ids[pick], names[pick]
    log(f'{len(ids)} texts, {dict(zip(*np.unique(names, return_counts=True)))}, exam {exam}')
    tick = time.time()
    table = fetch(files, Grams(c).rows(ids))
    log(f'n-grams {tuple(table.shape)}, rms {table.float().square().mean().sqrt():.4f}, {time.time() - tick:.1f} s')
    net = Net(c, o.length)
    variants = [{}] + [{k: float(x) for k, x in (y.split('=') for y in s.split(','))} for s in o.variant]
    first = files(P + 'embed_tokens.weight')[torch.as_tensor(ids).long()].to(dev)
    H = [first[:, :, None].expand(-1, -1, c['hc_count'], -1).float().clone() for _ in variants]
    for i, t in loader(files, c['num_hidden_layers']):
        for h, v in zip(H, variants):
            e = None
            if i + 1 in c['ple_layer_ids']:
                e = blurred(table.float(), v['table'], 1) if 'table' in v else table
            net.layer(i, Spoiled(t, v, i) if 'experts' in v or 'dense' in v else t, h, e, v)
        far = [float((h - H[0]).square().sum() / H[0].square().sum()) for h in H[1:]]
        if i % 8 == 7 or i < 2:
            log(f'layer {i}: rms {H[0].square().mean().sqrt():.3f} errors ' + ' '.join(f'{x:.4f}' for x in far))
    t = {k[len(P):].removesuffix('.weight'): files(k, dev).float() for k in files.where if k.startswith(P + 'hyper_connection_mixer')}
    ends = [net.end(t, h) for h in H]
    head = files('lm_head.weight', dev).float()
    if hasattr(net, 'used'):
        log(f'experts per token and layer with a limit: {net.used / net.times:.2f}')
    for v, y in zip(['the original', *o.variant], ends):
        log(f'{v}: ' + compare(head, ends[0], y, ids, names, exam))


if __name__ == '__main__':
    main()
