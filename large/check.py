"""Compares the engine with what the compressor has computed on the GPU: check.py FILE KEEP MODEL [places] [texts]

FILE: the weight file. KEEP: what compress.py or tune.py has saved with --keep. MODEL: folder of the original."""
import sys
import time

import numpy as np
import torch

import zerodram as zd
from compress import Files, dev, last_product, log

path, keep, model = sys.argv[1:4]
places, rows = int(sys.argv[4]) if len(sys.argv) > 4 else 4, int(sys.argv[5]) if len(sys.argv) > 5 else 8
k = torch.load(keep, weights_only=False)
T = k['test'].shape[1]
head, last = last_product(Files(model))
head, last = head[:, k['resid'].to(dev)], last[k['resid'].to(dev)]
unit = lambda x: x / np.sqrt(np.square(x).mean(-1, keepdims=True))
pick = np.linspace(0, len(k['test']) - 1, min(rows, len(k['test']))).astype(int)
ends = np.unique(np.linspace(T // places, T, places).astype(int))
m = zd.Model(path)
log(m.note())
states, wants, same, scores, start = [], [], [], [], time.time()
for r in pick:
    with m.session(T + 8) as s:
        done = 0
        for e in ends:
            states.append(s.append(k['test'][r, done:e]))
            scores.append(m.scores(states[-1]))
            done = e
            wants.append(k['want'][r * T + e - 1].numpy())
            same.append(k['states'][r * T + e - 1].numpy())
log(f'{len(pick) * T} tokens, {time.time() - start:.1f} s, {m.tier}')
h, y, x = np.stack(states), unit(np.stack(same)), unit(np.stack(wants))
norm = (h * y).sum(0) / (y * y).sum(0)  # the vector that the engine multiplies with
error = ((h - y * norm)**2).sum(1) / ((y * norm)**2).sum(1)
other = ((x - y)**2).mean(1)
log('engine against simulation:', np.array2string(np.sort(error), precision=6), 'median', np.median(error))
log('simulation against the original:', np.median(other))
p = (torch.tensor(x, device=dev) * last @ head.T).log_softmax(-1)
q = torch.tensor(np.stack(scores), device=dev).log_softmax(-1)
own = torch.tensor(np.stack([m.scores((a * norm).astype('f4')) for a in y]), device=dev).log_softmax(-1)
kl = lambda q: (p.exp() * (p - q)).sum(-1).mean().item()
log(f'KL at these places: engine {kl(q):.4f}, simulation {kl(own):.4f}')
