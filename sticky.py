"""Weak experts are asked only if the tokens just before needed them, too: what does it cost, how many reads does it save?

sticky.py MODEL DATA RULE... [--tests N] [--exam N]
RULE a:b:W — an expert with a share of at least a is asked; one with at least b, too, if it was among the first 8 of one of the
W tokens before. a:b:Wq — if it was asked by one of them. a:b:0 is the plain rule with a."""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from zlab import Files, Loader, Net, chunks, compare, dev, last_product, log, mixture

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('data')
p.add_argument('rules', nargs='+')
p.add_argument('--tests', type=int, default=4)
p.add_argument('--exam', type=int, default=24)
o = p.parse_args()
files, data = Files(o.model), np.load(o.data)
names = data['names']
pick = [i for i, x in enumerate(names) if list(names[:i]).count(x) < (o.exam if x == 'mmlu' else o.tests)]
test, names = data['test'][pick], [str(names[i]) for i in pick]
torch.backends.cuda.matmul.allow_tf32 = True
c, T = files.config, test.shape[1]
net, count = Net(c, T), c['num_hidden_layers']
E, K = net.E, net.top


def rule(text):
    a, b, w = text.split(':')
    a, b, asked, w = float(a), float(b), w.endswith('q'), int(w.rstrip('q'))

    def f(idx, share):  # rows of whole texts
        idx, s = idx.view(-1, T, K), share.view(-1, T, K)
        strong, weak = s >= a, s >= b
        if not w:
            return (s * strong).view(-1, K)
        if not asked:
            use = torch.zeros(len(idx), T + 1, E, device=dev)
            use[:, 1:].scatter_(2, idx, 1.)
            n = use.cumsum(1)[:, :T]  # uses before a token
            old = torch.zeros_like(n)
            old[:, w:] = n[:, :T - w]
            return (s * (strong | weak & ((n - old).gather(2, idx) > .5))).view(-1, K)
        last = torch.full((len(idx), E + 1), -10**6, device=dev)  # the token that asked it last
        out = torch.zeros_like(strong)
        for t in range(T):
            out[:, t] = ask = strong[:, t] | weak[:, t] & (t - last.gather(1, idx[:, t]) <= w)
            last.scatter_(1, torch.where(ask, idx[:, t], E), t)
        return (s * out).view(-1, K)
    return f


rules = {'all': lambda i, s: s, **{r: rule(r) for r in o.rules}}
ids = torch.as_tensor(test, device=dev).long()
x = files('model.embed_tokens.weight', 'cpu')[ids.flatten().cpu()].to(dev).float()
states = {k: x.clone() for k in rules}
used = {k: 0. for k in rules}
plain = sum(x != 'mmlu' for x in names) * T
routes = {k: np.full((count, plain, K), 255, 'u1') for k in rules}
for i, L in Loader(files, net, range(count)):
    for k, f in rules.items():
        X = states[k]
        for s in chunks(len(X), 8 * T):
            x = X[s]
            x = x + net.attention(x / net.rms(x) * L.n1 @ L.A, L) @ L.O
            z = x / net.rms(x) * L.n2
            idx, share = net.routes(z, L)
            share = f(idx, share)
            v = torch.where(share > 0, idx, 255)[:max(0, plain - s.start)]
            routes[k][i, s.start:s.start + len(v)] = v.cpu().numpy()
            used[k] += (share > 0).sum().item() / len(X) / count
            X[s] = x + mixture(z, L, idx, share)
    if i % 8 == 7:
        log(f'layer {i}')
subprocess.run('g++ -std=c++20 -O2 /content/lab/bound.cpp -o /content/bound', shell=True, check=True)


def reads(k):
    name = f'/content/sticky-{k.replace(":", "_")}.bin'
    routes[k].tofile(name)
    text = subprocess.run(['/content/bound', name, str(count), str(plain), str(K), str(E)], capture_output=True, text=True).stdout
    return ' '.join(x.split('for ')[1].split(':')[0].strip() + ' ' + x.split('half life 10: ')[1].split()[0]
                    for x in text.splitlines())


with ThreadPoolExecutor(6) as pool:
    read = dict(zip(rules, pool.map(reads, rules)))
ends = last_product(files)
for k in rules:
    log(f'== {k}: {used[k]:.2f} experts per token and layer; read per token with room for {read[k]}')
    if k != 'all':
        compare(ends, ends, net, states['all'], states[k], ids.flatten(), names)
