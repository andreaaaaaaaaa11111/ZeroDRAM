"""How well do routers know their experts early, and which experts should stay in memory?

ahead.py MODEL STATS [rows]"""
import subprocess
import sys

import numpy as np
import torch

from zlab import Files, Loader, Net, dev, layer, log

files, S = Files(sys.argv[1]), torch.load(sys.argv[2], mmap=True)
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 16
torch.backends.cuda.matmul.allow_tf32 = True
c = files.config
T = 1024
net, count = Net(c, T), c['num_hidden_layers']
pick = torch.linspace(0, S['N'] // T - 1, rows).long()
ids = S['ids'].view(-1, T)[pick]
x = files('model.embed_tokens.weight')[ids.flatten().to(dev)].float()
FAR = 5
old, use = [], torch.zeros(count, net.E, device=dev)
right, first = torch.zeros(FAR, count), torch.zeros(FAR, count)
for i, L in Loader(files, net, range(count)):
    y = x + net.attention(x / net.rms(x) * L.n1 @ L.A, L) @ L.O
    route = lambda s, k=net.top: (s / net.rms(s) * L.n2 @ L.R).topk(k, -1)[1]
    true = route(y)
    use[i] = torch.bincount(true.flatten(), minlength=net.E)
    old = [x] + old[:FAR - 1]
    for k, s in enumerate(old):  # the state k layers before the start of this one
        right[k, i] = (route(s)[:, :, None] == true[:, None]).any(2).float().mean()
        first[k, i] = (true[:, :, None] == route(s, 12)[:, None]).any(2).float().mean()
    x = layer(net, L, x)
for k in range(FAR):
    log(f'{k} layers early: of its first 8 are used {right[k, k:].mean():.3f}, of the used ones are in its first 12 '
        f'{first[k, k:].mean():.3f}; by layer ' + ' '.join(f'{v:.2f}' for v in right[k, ::6]))
r = torch.stack([S['routes', i].view(-1, T, net.top)[pick].flatten(0, 1) for i in range(count)]).numpy()
r.tofile('/content/routes.bin')
np.save('/content/use.npy', use.cpu().numpy())
u = use.sort(1, descending=True)[0].cumsum(1) / use.sum(1, keepdim=True)
log('share of the uses of the most frequent 1/8, 1/4, 1/2 of the experts of a layer: '
    + ' '.join(f'{u[:, net.E // k - 1].mean():.3f}' for k in (8, 4, 2)))
subprocess.run('g++ -std=c++20 -O2 /content/lab/cachesim.cpp -o /content/cachesim', shell=True, check=True)
for p in 1, 4:
    subprocess.run(f'/content/cachesim /content/routes.bin {count} {rows * T} {net.top} {net.E} {p}', shell=True)
