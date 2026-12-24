"""sticky.py without a GPU: applies the rules to routes and shares that drop.py has recorded, as if the states stayed the same.
The divergence is guessed from the squares of the shares that are left out, with the known values of plain rules.

stickysim.py ROUTES.npz RULE...     rules as in sticky.py"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

T, E = 1024, 128
f = np.load(sys.argv[1])
r, s = f['routes'].astype('i8'), f['shares'].astype('f4')
L, N, K = r.shape
KNOWN = {.05: .0031, .07: .0120, .08: .0227, .09: .0406, .10: .0642, .11: .0965, .12: .1470}


def rule(text):
    a, b, w = text.split(':')
    a, b, asked, w = float(a), float(b), w.endswith('q'), int(w.rstrip('q'))
    strong, weak = s >= a, s >= b
    if not w:
        return strong
    idx, st, we = (x.reshape(L * N // T, T, K) for x in (r, strong, weak))
    row = np.arange(len(idx))[:, None]
    last = np.full((len(idx), E), -10**6)
    out = np.zeros_like(st)
    for t in range(T):
        out[:, t] = ask = st[:, t] | we[:, t] & (t - last[row, idx[:, t]] <= w)
        i, k = np.nonzero(ask) if asked else np.nonzero(np.ones_like(ask))
        last[i, idx[i, t, k]] = t
    return out.reshape(L, N, K)


def study(text):
    ask = rule(text)
    name = f'/content/sim-{text.replace(":", "_")}.bin'
    np.where(ask, r, 255).astype('u1').tofile(name)
    text = subprocess.run(['/content/bound', name, str(L), str(N), str(K), str(E)], capture_output=True, text=True).stdout
    reads = [float(x.split('half life 10: ')[1].split()[0]) for x in text.splitlines()]
    return ask.sum() / N, float((s**2 * ~ask).sum() / N / L), reads


rules = [f'{a}:{a}:0' for a in KNOWN] + sys.argv[2:]
with ThreadPoolExecutor(5) as pool:
    out = dict(zip(rules, pool.map(study, rules)))
x = [0] + [out[f'{a}:{a}:0'][1] for a in KNOWN]
y = [0] + list(KNOWN.values())
print('rule: asked per token, squares left out, divergence (known or guessed) | reads with room for 5/10/20/30/50 %')
for k, (n, v, reads) in out.items():
    print(f'{k:14s} {n:5.0f} {v:.5f} {np.interp(v, x, y):.4f} | ' + ' '.join(f'{t:6.1f}' for t in reads), flush=True)
