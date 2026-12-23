"""What happens if a token does not ask experts with a small share? drop.py MODEL DATA [tests] [exam]"""
import sys

import numpy as np
import torch

import zlab
from zlab import Files, Loader, Net, chunks, compare, dev, last_product, log, mixture

files, data = Files(sys.argv[1]), np.load(sys.argv[2])
tests, exam = (int(x) for x in (sys.argv[3:] + [4, 24])[:2])
names = data['names']
pick = [i for i, x in enumerate(names) if list(names[:i]).count(x) < (exam if x == 'mmlu' else tests)]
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


rules = {'all': lambda s: s}
for v in (.03, .05, .07):
    rules[f'share {v}'] = least(v)
    rules[f'share {v}, sum 1'] = sum1(least(v))
rules['six, sum 1'] = sum1(first(6))
for v in (.05, .1, .15):
    rules[f'tail {v}'] = behind(v)
ids = torch.as_tensor(test, device=dev).long()
x = files('model.embed_tokens.weight', 'cpu')[ids.flatten().cpu()].to(dev).float()
states = {k: x.clone() for k in rules}
used = {k: 0. for k in rules}
for i, L in Loader(files, net, range(count)):
    for k, rule in rules.items():
        X = states[k]
        for s in chunks(len(X), 8 * T):
            x = X[s]
            x = x + net.attention(x / net.rms(x) * L.n1 @ L.A, L) @ L.O
            z = x / net.rms(x) * L.n2
            idx, share = net.routes(z, L)
            share = rule(share)
            used[k] += (share > 0).sum().item() / len(X) / count
            X[s] = x + mixture(z, L, idx, share)
ends = last_product(files)
for k in list(rules)[1:]:
    log(f'{k}: {used[k]:.2f} experts per token and layer')
    compare(ends, ends, net, states['all'], states[k], ids.flatten(), names)
