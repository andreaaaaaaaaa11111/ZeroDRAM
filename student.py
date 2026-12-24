"""The network of a file without experts in PyTorch, from the finished layers of compress.py: which step of the arithmetic makes the
difference between the engine and the simulation? student.py PARTS KEEP MODEL [texts of every kind]"""
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, '/content/zd6/large')
from compress import Files, Net, cached, codes, dev, gated, last_product, log

parts, keep, model = sys.argv[1:4]
many = int(sys.argv[4]) if len(sys.argv) > 4 else 1
k = torch.load(keep, weights_only=False, mmap=True)
files, names = Files(model), list(k['names'])
c, T = files.config, k['test'].shape[1]
net = Net(c, T)
kinds = list(dict.fromkeys(names))
pick = [[i for i, x in enumerate(names) if x == n][:many] for n in kinds]
pick, kind = [i for p in pick for i in p], [n for n, p in zip(kinds, pick) for _ in p]
at = torch.cat([torch.arange(i * T, i * T + T) for i in pick])
want, simulated = k['want'][at].to(dev), k['states'][at].to(dev)
resid, ids = k['resid'].to(dev), torch.as_tensor(k['test'][pick].astype('i8'), device=dev)
load = lambda i: pickle.load(open(f'{parts}/{i}.pickle', 'rb'))
whole = load('whole')
t = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev)
VECTORS = ['n1', 'z1', 'ao', 'zo', 'nq', 'nk', 'n2', 'z2', 'zd']
SCALES = [a + b for a in 'AOMD' for b in 'sb']  # scales and biases of the four products
# What is rounded to half precision, bfloat16 for the states, products with 11 bits.
VARIANTS = {'exact': ((), 0, 0), 'like the file': (VECTORS + SCALES, 0, 0)}
if len(sys.argv) > 5:
    VARIANTS |= {n: ([n], 0, 0) for n in VECTORS + SCALES}
else:
    VARIANTS |= {'half vectors': (VECTORS, 0, 0), 'half scales': (SCALES, 0, 0), 'bfloat16 states': ((), 1, 0),
                 'tf32 products': ((), 0, 1), 'like the simulation': ((), 1, 1)}


def first():
    q, _, scale, tokens = whole['first']
    E = torch.empty(q.shape[1], q.shape[0], device=dev)
    E[t(tokens.astype('i8'))] = (t(q).float().T * t(scale)[:, None]) * t(whole['input'])
    return E[ids.flatten()]


half = lambda x, yes: x.half().float() if yes else x


def rounded(x, yes):
    unit = 2.**x.abs().max().log2().floor()
    return half(x / unit, yes) * unit


def product(m, x, which, name, fast):
    q, scale, bias = m
    torch.backends.cuda.matmul.allow_tf32 = bool(fast)
    x, unit = codes(x)
    return x @ q * (unit * rounded(scale, name + 's' in which)) + rounded(bias, name + 'b' in which)


def layer(l, m, y, which, small, fast):
    v = lambda name: half(l[name], name in which)
    small = (lambda x: x.bfloat16().float()) if small else (lambda x: x)
    a = product(m[0], y / net.rms(y) * v('n1') - v('z1'), which, 'A', fast)
    a, b, d = a.split(net.cut, -1)
    part = lambda x, n: x.view(-1, T, n, net.HD).transpose(1, 2)
    a, b, d = part(a, net.H), part(b, net.G), part(d, net.G)
    a, b = net.turn(a / net.rms(a) * v('nq').repeat_interleave(net.H // net.G, 0)[:, None]), net.turn(b / net.rms(b) * v('nk')[:, None])
    one, width = torch.ones(net.G, net.HD, device=dev), l['cache'].view(net.G, 2, -1)
    h = net.attend(a, cached(b, one, width[:, 0]), cached(d, one, width[:, 1]))
    y = small(y + product(m[1], h * v('ao') - v('zo'), which, 'O', fast))
    h = gated(product(m[2], y / net.rms(y) * v('n2') - v('z2'), which, 'M', fast)) - v('zd')
    return small(y + product(m[3], h, which, 'D', fast))


states, start = {n: first() for n in VARIANTS}, time.time()
with torch.no_grad():
    for i in range(c['num_hidden_layers']):
        l = load(i)
        m = [(t(q).float(), t(s), t(b)) for q, _, s, b in l.pop('m')]
        l = {n: t(x) for n, x in l.items() if n != 'unit'}
        if i == 0:
            log({n: tuple(x.shape) for n, x in l.items()})
        for n, o in VARIANTS.items():
            states[n] = layer(l, m, states[n], *o)
        if i % 6 == 5:
            log(f'layer {i} ' + ', '.join(f'{n} {((x - states["exact"]).square().sum(1) / states["exact"].square().sum(1)).median():.5f}'
                                         for n, x in states.items()))
    head, last = last_product(files)
    head, last = head[:, resid], last[resid]
    q, _, scale, tokens = whole['table']
    w = t(q).float() * t(whole['norm'])[:, None] * t(scale)
    back = t(tokens.astype('i8')).argsort()
    states = {'simulation': simulated} | states
    log(f'{time.time() - start:.0f} s. KL and loss of ' + ', '.join(kind))
    unit = lambda x: x / net.rms(x)
    for n, y in states.items():
        out, far = [], (unit(y) - unit(simulated)).square().mean(1).view(-1, T).median(1).values
        for r in range(len(pick)):
            s = slice(r * T, r * T + T)
            p, o = (unit(want[s]) * last @ head.T).log_softmax(-1), (unit(y[s]) @ w)[:, back].log_softmax(-1)
            out.append(((p.exp() * (p - o)).sum(-1).mean().item(), -o[:-1].gather(1, ids[r, 1:, None]).mean().item()))
        log(f'{n:20s} KL ' + ' '.join(f'{a:.3f}' for a, _ in out) + f' | {np.mean([a for a, _ in out]):.4f} loss '
            f'{np.mean([b for _, b in out]):.4f} | from the simulation ' + ' '.join(f'{x:.3f}' for x in far.tolist()))
