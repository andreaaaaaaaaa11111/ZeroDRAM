"""parts.py FOLDER TEXTS.npz TOKENS: what each kind of rounding costs. All variants go through the original in FP32 at once."""
import sys, time, warnings
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/big/oss/large')
sys.argv, argv = sys.argv[:1], sys.argv
import gptoss as G
warnings.filterwarnings('ignore')
w = G.Weights(argv[1]); c = w.config
with np.load(argv[2]) as t: T = {k: t[k][-int(argv[3]):] if k.startswith('chat') else t[k][:int(argv[3])] for k in 'it3 py3 chat_it chat_math'.split()}
names, texts = list(T), list(T.values()); N = len(texts[0]); Q = len(texts)
C = np.load(S + '/t/oss/calib.npz')
A = dict(d=1, w=(.01, 1), last=(.03, 1))
VS = {'original': {}, 'first .03 columns': dict(first=(.03, 'c')), 'first .03 felt': dict(first=(.03, 's')), 'first .01 columns': dict(first=(.01, 'c')), 'first .01 felt': dict(first=(.01, 's')), 'first .005': dict(first=(.005, 0)),
      'cache': dict(k=1), 'cache in pairs': dict(k=2), 'experts in, quantile': dict(e='q'), 'o in, quantile': dict(o='q'),
      'new, .01': A | dict(a='q', e='q', o='q', k=2, first=(.01, 's')), 'new, .005': A | dict(a='q', e='q', o='q', k=2, first=(.005, 's')), 'new, .02': A | dict(a='q', e='q', o='q', k=2, first=(.02, 's'))}
V, label = list(VS.values()), list(VS)
def shape(name, how):
    # shift and factor of every dimension
    m, sd, top, q = C[name].astype('f8')
    if how == 'm': return m, np.ones(len(m))
    f = np.maximum(sd, .05 * np.sqrt((sd**2).mean()))
    if how == 'q': f = np.maximum(f, q / 2.576)
    if name[0] == 'e':  # a power of two for 32 inputs together
        b = np.sqrt((f**2).reshape(-1, 32).mean(1)); f = np.repeat(2.**np.rint(np.log2(b / np.median(b))), 32)
    return m, f
def as8(x, how, name, stat=None):
    if how == 1: return bits8(x, stat)
    m, f = shape(name, how); m, f = m.astype('f'), f.astype('f')
    y = bits8((x - m) / f) * f + m
    if stat is not None: stat.append((np.sqrt(((y - x)**2).mean(1) / (x**2).mean(1)).mean(), 0))
    return y
def bits8(x, stat=None):
    """As the engine: every row between its smallest and its largest number (and 0) in 256 steps."""
    lo, hi = np.minimum(x.min(1, keepdims=True), 0), np.maximum(x.max(1, keepdims=True), 0)
    s = (hi - lo) / 255; z = np.rint(-lo / s)
    y = ((np.clip(np.rint(x / s) + z, 0, 255) - z) * s).astype('f')
    if stat is not None: stat.append((np.sqrt(((y - x)**2).mean(1) / (x**2).mean(1)).mean(), (np.abs(x).max(1) / np.sqrt((x**2).mean(1))).mean()))
    return y
def part8(x, n=16):
    y = x.reshape(-1, n); s = np.abs(y).max(1, keepdims=True) / 127 + 1e-30
    return (np.rint(y / s) * s).reshape(x.shape).astype('f')
KV = {}
def pairs(x, how, key):
    # keys or values [N, K, hd]: one scale for a row of a head. how 2: after dimensions (pairs of them for keys) have been made equal
    f = np.ones((K, hd), 'f')
    if how == 2:
        if (i, key) not in KV:
            r = np.sqrt((x[1:].astype('d')**2).mean(0)); r = np.maximum(r, .1 * np.sqrt((r**2).mean(1, keepdims=True)))
            if key: a, b = r[:, :hd // 2], r[:, hd // 2:]; r = np.tile(np.sqrt((a**2 + b**2) / 2), 2)
            KV[i, key] = r.astype('f')
        f = KV[i, key]
    y = x / f; s = np.abs(y).max(2, keepdims=True) / 127 + 1e-30
    return (np.rint(y / s) * s * f).astype('f')
def even(W, fine):
    y, _, s = G.even(W, fine); return (y * s / 1.).astype('f')
o = G.Original(w); L = c['num_hidden_layers']; hd, H, K = c['head_dim'], c['num_attention_heads'], c['num_key_value_heads']
unit = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + c['rms_norm_eps'])
first = np.concatenate([w('model.embed_tokens.weight', t) for t in texts])
def felt():
    # how much an error in every dimension of the token vectors changes the outputs of all products, for states of the usual size
    path = S + '/t/oss/rms.npy'
    import os
    if not os.path.exists(path):
        x, r = [w('model.embed_tokens.weight', t) for t in texts], []
        for i in range(L):
            n1, n2 = w(f'model.layers.{i}.input_layernorm.weight'), w(f'model.layers.{i}.post_attention_layernorm.weight')
            size = lambda x: np.sqrt(np.median((np.concatenate(x)**2).mean(1)))
            r.append(size(x)); x = [y + o.attention(i, unit(y) * n1) for y in x]; r.append(size(x))
            z = np.concatenate(x); x = np.split(z + o.experts(i, unit(z) * n2)[1], Q)
        np.save(path, r); print('size of the states', np.round(r, 1))
    r, out = np.load(path), 0
    for i in range(L):
        p = f'model.layers.{i}.'
        for j, (n, W) in enumerate((('input', np.concatenate([w(p + f'self_attn.{m}_proj.weight') for m in 'qkv'])), ('post_attention', None))):
            n = w(p + n + '_layernorm.weight').astype('d')
            if W is None: W = np.concatenate([o.matrix(i, e, 'gate_up')[0] for e in range(0, 32, 8)])
            v = shape(('a' if j == 0 else 'e') + str(i), 's')[1]
            signal = ((W.astype('d')**2).sum(0) * v**2).sum()  # what the usual changes of the input do
            out = out + (n / r[2 * i + j])**2 * (W.astype('d')**2).sum(0) / signal
    return out
def rows3(x, fine):  # every row of a table
    y, _, s = G.grid(x.T, np.sqrt((x.astype('d')**2).mean(1)) * fine / G.ERROR); return (y * s).T.astype('f')
pad = -len(first) % 32
E = w('model.embed_tokens.weight', slice(0, 200000, 25)); FS = {0: np.ones(first.shape[1]), 'c': E.std(0)}
f = 1 / np.sqrt(felt()); FS['s'] = np.clip(f / np.median(f), 1 / 8, 8)
for k, f in FS.items():
    y = E / f; b = np.log2(np.sqrt((y**2).mean(1, keepdims=True)) * .03 / G.ERROR * 4 / np.abs(y).clip(1e-9)); print(k, 'factors', np.round(np.quantile(f / np.median(f), (0, .05, .5, .95, 1)), 2))
def table3(fine, how):
    f = FS[how].astype('f'); return (rows3(np.concatenate([first, first[:pad]]) / f, fine) * f)[:len(first)]
x = [table3(*v['first']) if v.get('first') else first for v in V]
r = c['rope_scaling']; speed = G.speeds(c['rope_theta'], hd, (r['factor'], r['original_max_position_embeddings'], r['beta_fast'], r['beta_slow']), False)
turn, more = np.arange(N)[:, None, None] * speed, .1 * np.log(r['factor']) + 1
cos, sin = (np.cos(turn) * more).astype('f'), (np.sin(turn) * more).astype('f')
def rope(y, n):
    a, b = np.split(y.reshape(N, n, hd), 2, -1); return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)
place = np.arange(N)[:, None] - np.arange(N)
stats = {k: [] for k in 'eado'}
t0 = time.time()
for i in range(L):
    p = f'model.layers.{i}.'
    n1, n2 = w(p + 'input_layernorm.weight'), w(p + 'post_attention_layernorm.weight')
    W = {n: w(p + f'self_attn.{n}_proj.weight') for n in 'qkvo'}; B = {n: w(p + f'self_attn.{n}_proj.bias') for n in 'qkvo'}
    W2 = {}
    for fine, sized in {v['w'] for v in V if v.get('w')}:
        fa, fo = (shape(f'{p2}{i}', 's')[1].astype('f') if sized else np.float32(1) for p2 in 'ao')
        W2[fine, sized] = {n: (even((W[n] * (fo if n == 'o' else fa)).T, fine).T / (fo if n == 'o' else fa)).astype('f') for n in 'qkvo'}
    sinks = w(p + 'self_attn.sinks'); hidden = (place < 0) | (place >= c['sliding_window'] if c['layer_types'][i] == 'sliding_attention' else False)
    for j, v in enumerate(V):
        y = unit(x[j]) * n1
        if v.get('a'): y = as8(y, v['a'], f'a{i}', stats['a'] if j == len(V) - 1 else None)
        M = W2[v['w']] if v.get('w') else W
        out = []
        for a in range(Q):
            q, k, u = (y[a * N:(a + 1) * N] @ M[n].T + B[n] for n in 'qkv')
            q, k, u = rope(q, H), rope(k, K), u.reshape(N, K, hd)
            if v.get('k'): k, u = pairs(k, v['k'], 1), pairs(u, v['k'], 0)
            z = np.empty((N, H, hd), 'f')
            for h in range(H):
                g = h * K // H
                s = np.concatenate([np.where(hidden, -np.inf, q[:, h] @ k[:, g].T / hd**.5), np.full((N, 1), sinks[h])], 1)
                s = np.exp(s - s.max(1, keepdims=True)); z[:, h] = (s / s.sum(1, keepdims=True))[:, :-1] @ u[:, g]
            out.append(z.reshape(N, -1))
        z = np.concatenate(out)
        if v.get('o'): z = as8(z, v['o'], f'o{i}', stats['o'] if j == len(V) - 1 else None)
        x[j] = x[j] + z @ M['o'].T + B['o']
    R, b = w(p + 'mlp.router.weight'), w(p + 'mlp.router.bias')
    y = [unit(a) * n2 for a in x]
    y = np.concatenate([as8(a, V[j]['e'], f'e{i}', stats['e'] if j == len(V) - 1 else None) if V[j].get('e') else a for j, a in enumerate(y)])
    s = y @ R.T + b; best = np.argsort(-s, 1, 'stable')[:, :c['num_experts_per_tok']]
    share = np.take_along_axis(s, best, 1); share = np.exp(share - share.max(1, keepdims=True)); share /= share.sum(1, keepdims=True)
    out = np.zeros_like(y); down = np.repeat([bool(v.get('d')) for v in V], Q * N)
    for e in np.unique(best):
        row, slot = np.nonzero(best == e)
        (A, a1), (D, d1) = o.matrix(i, e, 'gate_up'), o.matrix(i, e, 'down')
        u = y[row] @ A.T + a1; g, u = np.minimum(u[:, ::2], 7), np.clip(u[:, 1::2], -7, 7)
        z = g / (1 + np.exp(-1.702 * g)) * (u + 1); k = down[row]
        if k.any(): z[k] = bits8(z[k], stats['d'])
        out[row] += (z @ D.T + d1) * share[row, slot, None]
    x = [a + b for a, b in zip(x, np.split(out, len(V)))]
    if i % 6 == 5: print('layer', i, '%.0f s' % (time.time() - t0), flush=True)
norm = w('model.norm.weight'); z = [unit(a) * norm for a in x]
kl, same = np.zeros((len(V), Q)), np.zeros((len(V), Q)); n = 0
soft = lambda s: (lambda q: q - np.log(np.exp(q).sum(1, keepdims=True)))(s.astype('d') - s.max(1, keepdims=True))
head = w.raw('lm_head.weight'); full = [[] for _ in V]
for a in range(0, len(head), 8192):
    h = w('lm_head.weight', slice(a, a + 8192)); m = -len(h) % 32; h3 = {}
    for fine, sized in {v['last'] for v in V if v.get('last')}:
        f = shape('z', 's')[1].astype('f') if sized else np.float32(1)
        h3[fine, sized] = rows3(np.concatenate([h, h[:m]]) * f, fine)[:len(h)] / f
    for j, v in enumerate(V): full[j].append(z[j] @ (h3[v['last']] if v.get('last') else h).T)
P = None
for j in range(len(V)):
    q = soft(np.concatenate(full[j], 1)); full[j] = None
    if P is None: P = q
    kl[j] = (np.exp(P) * (P - q)).sum(1).reshape(Q, N)[:, 8:].mean(1); same[j] = (P.argmax(1) == q.argmax(1)).reshape(Q, N)[:, 8:].mean(1)
for j in range(len(V)): print('%-20s KL %.4f same %.3f | ' % (label[j], kl[j].mean(), same[j].mean()) + ' '.join('%s %.4f' % a for a in zip(names, kl[j])))
for k, name in dict(a='qkv in', o='o in', e='experts in', d='down in').items():
    s = np.array(stats[k]); print('%-11s relative error %.3f, largest / mean size %.1f' % (name, *s.mean(0)), 'worst layer %.3f' % s[:, 0].max())
print('%.0f s' % (time.time() - t0))
