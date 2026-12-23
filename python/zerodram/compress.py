"""Compress a small Llama-type model for this engine. One idea is used everywhere: a number is stored with a step in
proportion to the harm that its error does to the output of the network, measured as Fisher information on sample texts.

 1. statistics: one forward and backward pass over the samples. 2. order: hidden units, value dimensions, residual
 dimensions and tokens are renumbered so that small numbers meet. 3. token_table: finer for likely tokens. 4. layers:
 one product after the other is fitted to the inputs it will really receive, then rounded with error feedback. 5.
 widths: bits for every group of 4 dimensions of the key/value cache.

The model `m` is described in teacher.py. The names of the products are a (Q, K, V), o, m (gate, up) and d. `S` are the
statistics and `P` is the new order. docs/compression.md explains the method and gives the measurements behind it."""
import heapq
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .convert import write_compact
from .core import library
from .teacher import Net, gated, rms
from .tree import Coder, pack

PARTS = 'a', 'o', 'm', 'd'
# Rotation pairs (d, d+32): fast ones first, each half keeps its cosine part first.
FAST = np.r_[0:16, 32:48, 16:32, 48:64]


def address(a):
    return a.ctypes.data


# 1. statistics


def cache_shapes(m, net, ids, batch):
    """The usual size of every dimension of keys and values, relative to the others."""
    square = {}
    for a in range(0, min(len(ids), 16), batch):
        x = m['table'][ids[a:a + batch].ravel()]
        for i in range(len(m['layers'])):
            x, c = net.layer(i, x, True)
            for part in 'kv':
                square[i, part] = square.get((i, part), 0) + (c[part][:, :, 1:]**2).mean((0, 2))
    out = {}
    for (i, part), v in square.items():
        if part == 'k':
            v = np.tile((v[:, :32] + v[:, 32:]) / 2, (1, 2))  # both parts of a rotation share a unit
        out[i, part] = np.sqrt(v / v.mean(1, keepdims=True))
    return out


def loss_gradient(m, f, rng, add):
    """The gradient of the loss at the last layer. The labels are drawn from the model itself: this gives Fisher
    information."""
    table, r = m['table'], rms(f)
    h = f / r * m['norm']
    g, spread = np.empty_like(h), np.zeros(len(table))
    add('head', h.T @ h)
    add('n', len(h))
    for i in range(0, len(h), 256):
        p = h[i:i + 256] @ table.T
        p -= p.max(1, keepdims=True)
        np.exp(p, out=p)
        p /= p.sum(1, keepdims=True)
        spread += (p * (1 - p)).sum(0)
        c = np.cumsum(p, 1)
        label = np.minimum((c < rng.random((len(c), 1)) * c[:, -1:]).sum(1), len(table) - 1)
        g[i:i + 256] = p @ table - table[label]
    add('p', spread)
    return Net.norm_back(g, f, r, m['norm'])


def statistics(m, ids, jobs=3, batch=8, seed=0):
    """What the later steps need to know, as means per token:

    x, u [layer, product]: second moments and means of the inputs, g: squared gradients of the outputs, c [layer, k or
    v]: E[(largest entry * gradient)^2] of the cache, head and emb: second moments of the last hidden state and of the
    gradient at the token table, p: p*(1-p) of every token, shape: see cache_shapes."""
    rows, time = ids.shape
    net, layers = Net(m, time), len(m['layers'])
    shape = cache_shapes(m, net, ids, batch)

    def one(a):
        total = {}

        def add(key, value):
            total[key] = total[key] + value if key in total else value

        states = [m['table'][ids[a:a + batch].ravel()]]
        for i in range(layers):
            states.append(net.layer(i, states[-1]))
        g = loss_gradient(m, states[-1], np.random.default_rng((seed, a)), add)
        for i in range(layers - 1, -1, -1):
            _, c = net.layer(i, states[i], True)
            states.pop()

            def out(part, t):
                if part == 'cache':
                    for j, u in zip('kv', t):
                        largest = np.abs(c[j] / shape[i, j][None, :, None]).max(-1, keepdims=True)
                        add(('c', i, j), ((u * largest)**2).sum((0, 2)))
                    return
                e = t * t
                q = e.mean(0)
                w = (e / (q + .02 * q.mean() + 1e-30)).mean(1)
                w = .5 + .5 * w / w.mean()  # half of the weight follows the share of a token in the loss
                y = c[part]
                add(('g', i, part), e.sum(0))
                add(('x', i, part), w @ (y * y))
                add(('u', i, part), w @ y)

            g = net.back(i, g, c, out)
        add('emb', g.T @ g)
        return total

    sums = {}
    with ThreadPoolExecutor(jobs) as pool:
        for part in pool.map(one, range(0, rows, batch)):
            for key, value in part.items():
                sums[key] = sums.get(key, 0) + value
    n = sums.pop('n')
    return {key: value / n for key, value in sums.items()} | dict(shape=shape)


def fisher(S, i, part, floor=.1):
    """Squared gradient per output. The floor covers effects that the gradient misses, such as large errors in the
    softmax."""
    g = S['g', i, part].astype('d')
    return g + floor * g.mean()


# 2. order


def nest(first, second, size):
    """An order for a dimension with two uses: sorted by `first`, then every group of `size` sorted by `second`."""
    groups = np.argsort(first, kind='stable').reshape(-1, size)
    return np.concatenate([g[np.argsort(second[g], kind='stable')] for g in groups])


def order(m, S):
    """Renumbering that costs nothing at run time."""
    dim, heads, kv = len(m['norm']), m['heads'], m['kv']
    size = lambda a, axis: np.sqrt((a * a).mean(axis))
    level = lambda a, axis: np.log2(size(a, axis) + 1e-12)
    inputs, outputs, hidden, value = np.zeros(dim), np.zeros(dim), [], []
    for i, w in enumerate(m['layers']):
        scaled = {}  # the weights in units of the effect of an error
        for part in PARTS:
            mean = S['u', i, part]
            spread = np.maximum(S['x', i, part] - mean * mean, 0)
            scaled[part] = w[part] * np.sqrt(fisher(S, i, part)) * np.sqrt(spread + .01 * spread.mean())[:, None]
        a, o, both, d = (scaled[part] for part in PARTS)
        half = both.shape[1] // 2
        inputs += level(a, 1) + 2 * level(both, 1)
        outputs += level(o, 0) + 2.7 * level(d, 0)
        hidden.append(nest(level(both[:, :half], 0) + level(both[:, half:], 0), size(d, 1), 16))
        v = size(a[:, (heads + kv) * 64:], 0).reshape(kv, 64)
        use = level(o, 1).reshape(kv, heads // kv, 64).mean(1)
        value.append(np.stack([nest(v[g], use[g], 32) for g in range(kv)]))
    return dict(resid=nest(outputs, inputs, 32), hidden=hidden, value=value)


# 5. widths


def widths(m, S, P, bits, low=2):
    """Bits of the cache: every extra bit goes where it lowers the expected divergence most.

    The error of a row is proportional to its largest entry, so the statistic is E[(largest entry * gradient)^2].
    Returns [layer, kv, keys or values, 16] and the expected divergence."""
    layers, kv = len(m['layers']), m['kv']
    out = np.full((layers, kv, 2, 16), low)
    queue, used, loss = [], out.sum(), 0
    for i in range(layers):
        for j, part in enumerate('kv'):
            harm = S['c', i, part] * S['shape'][i, part]**2 / 6  # divergence of one dimension: harm * 4^-bits
            if part == 'k':
                harm = np.tile((harm[:, :32] + harm[:, 32:]) / 2, (1, 2))
            for g in range(kv):
                place = FAST if part == 'k' else P['value'][i][g]
                for b, x in enumerate(harm[g][place].reshape(16, 4).sum(1)):
                    loss += x * 4.**-low
                    queue.append((-x * 4.**-low, i, g, j, b))
    heapq.heapify(queue)
    while used < bits * out.size and queue:
        x, *at = heapq.heappop(queue)
        out[tuple(at)] += 1
        used += 1
        loss += x * .75
        if out[tuple(at)] < 8:
            heapq.heappush(queue, (x / 4, *at))
    return out, loss


# 3. and 4.: rounding


def upper(covariance, damp=.001):
    """Upper Cholesky factor of the damped inverse, in row-major order for the solver."""
    k = len(covariance)
    a = covariance.astype('d')
    a = np.linalg.inv(a + np.eye(k) * (damp * np.trace(a) / k + 1e-30))
    return np.ascontiguousarray(np.linalg.cholesky(a).T, 'f')


def rounded(W, covariance, importance, step, jobs=6):
    """W ~ q * a[inputs] * c[outputs] with trellis integers q. covariance: of the inputs.

    Returns q, a, c, the size in bytes, and the real values before rounding, with the feedback of earlier rows, in units
    a*c."""
    k, n = W.shape
    U = upper(covariance)
    c = (.5 / np.sqrt(importance)).astype('f')
    a = np.maximum(step * np.diag(U), np.abs(W / c).max(1) / 3800).astype('f')
    W, q = np.array(W, 'f', order='C'), np.empty((k, n), 'i2')
    library().zd_round(address(W), k, n, address(U), address(a), address(c), jobs, address(q))
    return q, a, c, pack(q, True, coder=Coder('compact'), size=True), W / a[:, None] / c


def token_table(m, S, P, step, floor):
    """The rounded token table, its tokens in an order that brings small numbers together, and the table as the engine
    sees it."""
    table, resid = m['table'], P['resid']
    covariance = (S['head'] + S['emb'])[np.ix_(resid, resid)]  # a row is used as input and as output
    importance = np.maximum(S['p'], 0) + floor
    W = table.T[resid]
    need = (W * W * (np.diag(upper(covariance))**2)[:, None]**-1).sum(0) * importance
    tokens = np.argsort(need, kind='stable')
    q, a, c, size, _ = rounded(W[:, tokens], covariance, importance[tokens], step)
    seen = np.empty_like(table)
    seen[np.ix_(tokens, resid)] = (q * a[:, None] * c).T
    return dict(q=q, a=a, c=c, order=tokens, float=seen, bytes=size)


def place(m, P, i, part):
    """Storage order of the inputs and outputs of a product."""
    heads, kv = m['heads'], m['kv']
    resid, hidden, value = P['resid'], P['hidden'][i], P['value'][i]
    if part == 'a':
        turned = [64 * j + FAST for j in range(heads + kv)]
        return resid, np.concatenate(turned + [64 * (heads + kv + g) + value[g] for g in range(kv)])
    if part == 'o':
        return np.concatenate([64 * j + value[j * kv // heads] for j in range(heads)]), resid
    if part == 'd':
        return hidden, resid
    groups = hidden.reshape(-1, 16)  # 16 gate columns, then the 16 matching up columns
    return resid, np.stack([groups, len(hidden) + groups], 1).ravel()


def layers(m, S, P, ids, table, step, damp=.01, jobs=4, rows=16, log=print):
    """Teacher and student run side by side over all samples, layer by layer.

    Every product is fitted by least squares to the inputs that the student really has, towards the outputs of the
    teacher (for o and d: whatever brings the residual stream back to the teacher), then rounded. The noise of
    activations and cache is left
    out: it cannot be corrected and only disturbs the fit. table: the token table of the student.

    Returns one dict per layer: for every product q, a and c as in `rounded`, the mean of the inputs, the bias of the
    outputs and the real values. The student computes (x - mean) @ (q*a*c) + bias."""
    count, time = ids.shape
    dim, net = len(m['norm']), Net(m, time)
    teacher, student = m['table'][ids], table[ids]
    middle = np.empty_like(teacher)  # what o receives in the student
    parts = [slice(i, i + rows) for i in range(0, count, rows)]
    out, total, late, pool = [], 0, None, ThreadPoolExecutor(jobs)

    def solve(i, part, samples):
        """samples(slice) -> inputs of the student, targets, weight of every token. Returns the product as a
        function."""
        nonlocal total
        start = m['layers'][i][part]
        k, n = start.shape
        xx, xy, sx, sy, weight = np.zeros((k, k)), np.zeros((k, n)), np.zeros(k), np.zeros(n), 0

        def moments(c):
            X, Y, w = samples(c)
            if w is None:
                return X.T @ X, X.T @ Y, X.sum(0, dtype='d'), Y.sum(0, dtype='d'), len(X)
            Z = X * w[:, None]
            return X.T @ Z, Z.T @ Y, Z.sum(0, dtype='d'), w @ Y, float(w.sum())

        for u in pool.map(moments, parts):
            xx += u[0]
            xy += u[1]
            sx += u[2]
            sy += u[3]
            weight += u[4]
        mean, bias = sx / weight, sy / weight
        xx = xx / weight - np.outer(mean, mean)
        xy = xy / weight - np.outer(mean, bias)
        ridge = damp * np.trace(xx) / k  # pulls towards the weights of the teacher
        W = np.linalg.solve(xx + np.eye(k) * ridge, xy + ridge * start).astype('f')
        ins, outs = place(m, P, i, part)
        importance = fisher(S, i, part)[outs]
        q, a, c, size, real = rounded(W[np.ix_(ins, outs)], xx[np.ix_(ins, ins)], importance, step)
        total += size
        mean, bias = mean.astype('f'), bias.astype('f')
        out[-1][part] = dict(q=q, a=a, c=c, mean=mean[ins], bias=bias[outs], real=real)
        final = np.empty_like(W)
        final[np.ix_(ins, outs)] = q * (c * a[:, None])
        shift = bias - mean @ final
        return lambda X: X @ final + shift

    flat = lambda x: x.reshape(-1, dim)
    norm = lambda x, n: x / rms(x) * n
    for i, t in enumerate(m['layers']):
        out.append({})

        def first(c):
            x, y = flat(teacher[c]), flat(student[c])
            if late:
                y += late(y)  # the last product of the layer before
            Y = norm(x, t['n1']) @ t['a']
            x += net.attend(*net.split(Y))[0] @ t['o']
            return norm(y, t['n1']), Y, None

        a = solve(i, 'a', first)

        def second(c):
            x, y = flat(teacher[c]), flat(student[c])
            h = net.attend(*net.split(a(norm(y, t['n1']))))[0]
            flat(middle[c])[:] = h
            return h, x - y, 1 / (x * x).mean(1)

        o = solve(i, 'o', second)

        def third(c):
            x, y = flat(teacher[c]), flat(student[c])
            y += o(flat(middle[c]))
            Y = norm(x, t['n2']) @ t['m']
            x += gated(Y)[0] @ t['d']
            return norm(y, t['n2']), Y, None

        both = solve(i, 'm', third)
        hidden = lambda y, both=both, n=t['n2']: gated(both(norm(y, n)))[0]

        def fourth(c):
            x, y = flat(teacher[c]), flat(student[c])
            return hidden(y), x - y, 1 / (x * x).mean(1)

        d = solve(i, 'd', fourth)
        late = lambda y, hidden=hidden, d=d: d(hidden(y))
        if i % 5 == 4 or i + 1 == len(m['layers']):
            log(f'layer {i + 1}: {total / 1e6:.1f} MB')
    pool.shutdown()
    return out, total


# the file


def export(path, m, S, P, L, table, w, positions=8192, small=True, text=None, note=None):
    """Input scales and means go into the normalisation weights, the units of the cache into the columns around it."""
    heads, kv, resid, records = m['heads'], m['kv'], P['resid'], []
    owner = [j * kv // heads for j in range(heads)]  # the key/value head of every query head
    for i, x in enumerate(L):
        a, o, g, d = (x[part] for part in PARTS)
        uk = S['shape'][i, 'k'][:, FAST] / 127
        uv = np.stack([S['shape'][i, 'v'][j][P['value'][i][j]] for j in range(kv)]) / 127
        unit = np.concatenate([uk[j] for j in owner] + [1 / u for u in uk] + [1 / u for u in uv])
        up = np.ones(2 * len(d['a']))
        up.reshape(-1, 2, 16)[:, 1] = d['a'].reshape(-1, 16)
        t = m['layers'][i]
        records.append(dict(
            m=[(a['q'], a['c'] * unit, a['bias'] * unit), (o['q'], o['c'], o['bias']),
               (g['q'], g['c'] * up, g['bias'] * up), (d['q'], d['c'], d['bias'])],
            n1=t['n1'][resid] * a['a'], z1=a['mean'] * a['a'], n2=t['n2'][resid] * g['a'], z2=g['mean'] * g['a'],
            ao=o['a'] * np.concatenate([uv[j] for j in owner]), zo=o['mean'] * o['a'], zd=d['mean'] * d['a'],
            cache=w[i]))
    model = dict(table=(table['q'], table['c'], table['order']), input=table['a'], norm=m['norm'][resid] * table['a'],
                 layers=records, theta=m['theta'])
    return write_compact(path, model, positions, small, text, note)


def build(path, m, ids, step=1.114e-4, table_step=1.83e-4, cache_bits=5.25, floor=1e-5, small=True, positions=8192,
          text=None, note=None, log=print):
    """All steps. ids [rows, tokens]: samples; the first 256 rows are used for the statistics."""
    S = statistics(m, ids[:256])
    log('statistics')
    P = order(m, S)
    w, _ = widths(m, S, P, cache_bits)
    table = token_table(m, S, P, table_step, floor)
    log(f"token table: {table['bytes'] / 1e6:.1f} MB")
    L, _ = layers(m, S, P, ids, table['float'], step, log=log)
    size = export(path, m, S, P, L, table, w, positions, small, text, note)
    log(f'{path}: {size / 1e6:.1f} MB')
    return size


# The compressed model in floating point, to study what one part of it costs


def codes(x):
    """UINT8 activations with one range per row, as the engine makes them."""
    low, high = np.minimum(x.min(1, keepdims=True), 0), np.maximum(x.max(1, keepdims=True), 0)
    scale = (high - low) / 255 + 1e-30
    zero = np.round(-low / scale)
    return (np.clip(np.round(x / scale) + zero, 0, 255) - zero) * scale


def cached(x, shape, w, places):
    """Keys or values [batch, kv, time, 64] as the cache returns them. w: [kv, 16] widths, places: [kv, 64] storage
    order."""
    y = np.empty_like(x)
    for g in range(x.shape[1]):
        bits = np.empty(64)
        bits[places[g]] = np.repeat(w[g], 4)
        step = (shape[g] * 2.**(8 - bits)).astype('f')
        largest = np.abs(x[:, g] / (step * (2.**(bits - 1) - 1)).astype('f')).max(-1, keepdims=True) + 1e-30
        y[:, g] = np.round(x[:, g] / (step * largest)) * step * largest
    return y


def simulate(m, S, P, L, table, w, ids, exact=(), batch=16):
    """Hidden states of the compressed model. exact: parts to leave unrounded, among codes, cache."""
    net, kv = Net(m, ids.shape[1]), m['kv']
    x = table[ids.ravel()]

    def product(i, part, X):
        r = L[i][part]
        ins, outs = place(m, P, i, part)
        b = (X[:, ins] - r['mean']) * r['a']
        y = np.empty((len(X), len(outs)), 'f')
        y[:, outs] = (b if 'codes' in exact else codes(b)) @ (r['q'] * r['c']).astype('f') + r['bias']
        return y

    def attend(i, a):
        out, step = [], batch * net.T
        for at in range(0, len(a), step):
            q, k, v = net.split(a[at:at + step])
            if 'cache' not in exact:
                k = cached(k, S['shape'][i, 'k'], w[i, :, 0], [FAST] * kv)
                v = cached(v, S['shape'][i, 'v'], w[i, :, 1], P['value'][i])
            out.append(net.attend(q, k, v)[0])
        return np.concatenate(out)

    for i, t in enumerate(m['layers']):
        x = x + product(i, 'o', attend(i, product(i, 'a', x / rms(x) * t['n1'])))
        x = x + product(i, 'd', gated(product(i, 'm', x / rms(x) * t['n2']))[0])
    return x / rms(x) * m['norm']
