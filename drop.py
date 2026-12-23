"""What happens if a token does not ask experts with a small share?

drop.py MODEL DATA [--tests N] [--exam N] [--routes FILE] RULE...
RULE: share.05 (experts with less are not asked), one.05 (and the others take their part), tail.1 (the last ones, as long as
their sum is below), first6. FILE: gets the routes of the longest texts with their shares, for policy.cpp."""
import argparse

import numpy as np
import torch

import zlab
from zlab import Files, Loader, Net, chunks, compare, dev, last_product, log, mixture

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('data')
p.add_argument('rules', nargs='+')
p.add_argument('--tests', type=int, default=4)
p.add_argument('--exam', type=int, default=24)
p.add_argument('--routes', default='')
o = p.parse_args()
files, data = Files(o.model), np.load(o.data)
names = data['names']
pick = [i for i, x in enumerate(names) if list(names[:i]).count(x) < (o.exam if x == 'mmlu' else o.tests)]
test, names = data['test'][pick], [str(names[i]) for i in pick]
torch.backends.cuda.matmul.allow_tf32 = True
c, T = files.config, test.shape[1]
net, count = Net(c, T), c['num_hidden_layers']


def least(v):  # experts with a smaller share are not asked
    return lambda s: s * (s >= v)


def sum1(f):  # .. and the others take their part
    return lambda s: f(s) / f(s).sum(-1, keepdim=True)


def first(k):
    return lambda s: torch.cat([s[:, :k], torch.zeros_like(s[:, k:])], 1)


def behind(v):  # the last ones, as long as their sum is below v
    def f(s):
        tail = s.flip(-1).cumsum(-1).flip(-1)
        return s * (tail > v)
    return f


KINDS = dict(share=lambda v: least(float(v)), one=lambda v: sum1(least(float(v))), tail=lambda v: behind(float(v)),
             first=lambda v: first(int(v)))
rules = {'all': lambda s: s}
for r in o.rules:
    kind = r.rstrip('.0123456789')
    rules[r] = KINDS[kind](r[len(kind):])
ids = torch.as_tensor(test, device=dev).long()
x = files('model.embed_tokens.weight', 'cpu')[ids.flatten().cpu()].to(dev).float()
states = {k: x.clone() for k in rules}
used = {k: 0. for k in rules}
plain = sum(x != 'mmlu' for x in names) * T
routes = [np.empty((count, plain, net.top), t) for t in ('u1', 'f2')]
for i, L in Loader(files, net, range(count)):
    for k, rule in rules.items():
        X = states[k]
        for s in chunks(len(X), 8 * T):
            x = X[s]
            x = x + net.attention(x / net.rms(x) * L.n1 @ L.A, L) @ L.O
            z = x / net.rms(x) * L.n2
            idx, share = net.routes(z, L)
            if k == 'all':
                for out, v in zip(routes, (idx, share)):
                    v = v[:max(0, plain - s.start)]
                    out[i, s.start:s.start + len(v)] = v.cpu().numpy()
            share = rule(share)
            used[k] += (share > 0).sum().item() / len(X) / count
            X[s] = x + mixture(z, L, idx, share)
if o.routes:  # the texts one after another, those with questions are left out
    np.savez(o.routes, routes=routes[0], shares=routes[1])
ends = last_product(files)
for k in list(rules)[1:]:
    log(f'{k}: {used[k]:.2f} experts per token and layer')
    compare(ends, ends, net, states['all'], states[k], ids.flatten(), names)
