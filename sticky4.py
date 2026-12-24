"""sticky.py for DeepSeek V4: weak experts are asked only if the tokens just before needed them, too.

sticky4.py MODEL DATA RULE... [--tests N] [--exam N] [--layers N]      with PYTHONPATH=…/large
The shares are those before the scale of the model: six numbers with the sum 1."""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import compress
from compress import chunks, dev, log
from deepseek import BRANCHES, Files, Head, Loader, Net, answers

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('data')
p.add_argument('rules', nargs='+')
p.add_argument('--tests', type=int, default=2)
p.add_argument('--exam', type=int, default=6)
p.add_argument('--layers', type=int, default=0)
o = p.parse_args()
files, data = Files(o.model), np.load(o.data)
names = data['names']
pick = [i for i, x in enumerate(names) if list(names[:i]).count(x) < (o.exam if x == 'mmlu' else o.tests)]
test, names = data['test'][pick], [str(names[i]) for i in pick]
torch.backends.cuda.matmul.allow_tf32 = True
answers(files)
T = test.shape[1]
net = Net(files.config, T)
E, K, count = net.E, net.top, o.layers or net.count


def rule(text):
    a, b, w = text.split(':')
    a, b, w = float(a), float(b), int(w)

    def f(idx, share):  # rows of whole texts, without the shared expert
        idx, s = idx.view(-1, T, K), share.view(-1, T, K)
        ask = s >= a
        if w:
            use = torch.zeros(len(idx), T + 1, E, device=dev)
            use[:, 1:].scatter_(2, idx, 1.)
            n = use.cumsum(1)[:, :T]
            old = torch.zeros_like(n)
            old[:, w:] = n[:, :T - w]
            ask |= (s >= b) & ((n - old).gather(2, idx) > .5)
        return (s * ask).view(-1, K)
    return f


rules = {'all': lambda i, s: s, **{r: rule(r) for r in o.rules}}
ids = torch.as_tensor(test, device=dev).long()
H = files('embed.weight')[ids.flatten()][:, None].repeat(1, BRANCHES, 1).bfloat16()
states = {k: H.clone() for k in rules}
used = {k: 0. for k in rules}
plain = sum(x != 'mmlu' for x in names) * T
routes = {k: np.full((count, plain, K), 255, 'u1') for k in rules}
sizes = []
for i, L in Loader(files, net, range(count)):
    for k, f in rules.items():
        H = states[k]
        for s in chunks(len(ids), 8):
            s = slice(s.start * T, s.stop * T)
            h = net.first(L, H[s].float())
            x, after, c = net.mix(h, L.HF)
            z = net.norm(x) * L.n2
            idx, share = net.route(z @ L.R, L, ids.flatten()[s])
            mine = share[:, :K] / net.scale
            if k == 'all' and not s.start:
                sizes.append(mine.sort(1, descending=True)[0].mean(0))
            mine = f(idx[:, :K], mine)
            share[:, :K] = mine * net.scale
            v = torch.where(mine > 0, idx[:, :K], 256)[:max(0, plain - s.start)]
            # 255 means nothing in the files for bound.cpp; the expert 255 itself becomes 254 (a tiny error in the counts)
            v = torch.where(v == 255, 254, v).clamp(max=255)
            routes[k][i, s.start:s.start + len(v)] = v.cpu().numpy()
            used[k] += (mine > 0).sum().item() / len(H) / count
            idx = torch.where(share > 0, idx, E + 1)
            out = torch.zeros_like(z)
            order = idx.flatten().argsort(stable=True)
            n = torch.bincount(idx.flatten(), minlength=E + 2).tolist()
            at = 0
            for e in range(E + 1):
                if n[e]:
                    w = order[at:at + n[e]]
                    row = w // (K + 1)
                    out.index_add_(0, row, net.gated(z[row] @ L.m(e)) @ L.d(e) * share.flatten()[w, None])
                at += n[e]
            H[s] = net.join(out, h, after, c).bfloat16()
    if i % 6 == 5 or i + 1 == count:
        log(f'layer {i}: shares ' + ' '.join(f'{v:.3f}' for v in sizes[-1].tolist())
            + f', {torch.cuda.max_memory_allocated() / 1e9:.0f} GB')
log('mean shares ' + ' '.join(f'{v:.3f}' for v in torch.stack(sizes).mean(0).tolist()))
subprocess.run('g++ -std=c++20 -O2 /content/lab/bound.cpp -o /content/bound', shell=True, check=True)


def reads(k):
    name = f'/content/sticky4-{k.replace(":", "_")}.bin'
    routes[k].tofile(name)
    text = subprocess.run(['/content/bound', name, str(count), str(plain), str(K), str(E)], capture_output=True, text=True).stdout
    return ' '.join(x.split('for ')[1].split(':')[0].strip() + ' ' + x.split('half life 10: ')[1].split()[0]
                    for x in text.splitlines())


with ThreadPoolExecutor(6) as pool:
    read = dict(zip(rules, pool.map(reads, rules)))
head = Head(files, net)
end = files('head.weight'), head.last
X = {k: torch.cat([head(H[s].float()) for s in chunks(len(H), 1 << 14)]) for k, H in states.items()}
for k in rules:
    log(f'== {k}: {used[k]:.2f} experts per token and layer; read per token with room for {read[k]}')
    if k != 'all':
        compress.compare(end, end, net, X['all'], X[k], ids.flatten(), names)
