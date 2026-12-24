"""Which experts will the next tokens need? A linear guess from the experts of the last tokens against counts that fade.

learn.py routes STATISTICS OUT.npy   the routes of the sample texts [tokens, layers, top], bytes
learn.py fit ROUTES.npy [RANK...]    fits on most texts, then plays a buffer with the others
"""
import subprocess
import sys
import time

import numpy as np
import torch

T, E, HALF = 1024, 128, 10.
start = time.time()


def log(*x):
    print(f'{time.time() - start:6.0f} s', *x, flush=True)


if sys.argv[1] == 'routes':
    S = torch.load(sys.argv[2], mmap=True)
    L = len([k for k in S if isinstance(k, tuple) and k[0] == 'routes'])
    r = torch.stack([S['routes', i].view(-1, S['routes', i].shape[-1]).to(torch.uint8) for i in range(L)], 1)
    np.save(sys.argv[3], r.numpy())
    log(r.shape)
    raise SystemExit

torch.set_num_threads(10)
r = torch.as_tensor(np.load(sys.argv[2]).astype('i8'))
N, L, K = r.shape
A, texts = L * E, N // T
r = r + torch.arange(L)[None, :, None] * E  # the number of an expert in the whole model
test = min(24, texts // 5)
order = torch.randperm(texts, generator=torch.Generator().manual_seed(1))
train, held = order[test:], order[:test]
log(f'{texts} texts, {test} for the test, {A} experts')


def uses(pick):
    u = torch.zeros(len(pick), T, A)
    for i, p in enumerate(pick):
        u[i].scatter_(1, r[p * T:(p + 1) * T].flatten(1), 1.)
    return u


def past(u, half):
    """Counts that fade, with the token itself."""
    x, d = u.clone(), 2.**(-1 / half)
    for t in range(1, T):
        x[:, t] += x[:, t - 1] * d
    return x * (1 - d)


def future(u, half):
    y, d = torch.zeros_like(u), 2.**(-1 / half)
    for t in range(T - 2, -1, -1):
        y[:, t] = u[:, t + 1] + y[:, t + 1] * d
    return y * (1 - d)


SPEEDS = (3., 10., 40., 200.)
usual = torch.zeros(A)
G = torch.zeros(A, A)                                 # x x' of the counts with a half life of 20
C = torch.zeros(A, A)                                 # x y'
own, target = torch.zeros(A, 6, 6), torch.zeros(A, 6)  # every expert alone: its counts, 1, and its future
mean, count = torch.zeros(A), 0
batch = 16
for i in range(0, len(train), batch):
    u = uses(train[i:i + batch])
    y = future(u, HALF)[:, 16:-16:3].flatten(0, 1)
    f = [past(u, h)[:, 16:-16:3].flatten(0, 1) for h in SPEEDS]
    x = past(u, 20.)[:, 16:-16:3].flatten(0, 1)
    usual += u.sum((0, 1))
    F = torch.stack([*f, torch.ones_like(y), y], 2)
    own += torch.einsum('nea,neb->eab', F, F)
    G += x.T @ x
    C += x.T @ y
    mean += x.sum(0)
    count += len(x)
    if i % (4 * batch) == 0:
        log(f'texts {i}')
usual /= len(train) * T
# every expert alone, pulled to what is right for all
S0 = own[:, :5, :5]
t0 = own[:, :5, 5]
common = torch.linalg.solve(S0.sum(0) + 1e-3 * torch.eye(5), t0.sum(0))
ridge = torch.diag_embed(S0.diagonal(dim1=1, dim2=2).mean(0)) * .3
w = torch.linalg.solve(S0 + ridge, t0 + (ridge @ common))
log('common weights of the counts', [round(float(v), 3) for v in common])
# the others: y ~ x B with a low rank, for the centred counts
ym = own[:, 4, 5] / count
m = mean / count
G = G / count - torch.outer(m, m)
C = C / count - torch.outer(m, ym)
ranks = [int(x) for x in sys.argv[3:]] or [16, 64]
best = {}
for damp in (.03, .3):
    H = G + damp * G.diagonal().mean() * torch.eye(A)
    B = torch.linalg.solve(H, C)
    # The best rank-k map for the inputs' covariance: project the predictions.
    P = C.T @ B
    e, V = torch.linalg.eigh(P + P.T)
    V = V.flip(1)
    for k in ranks:
        best[damp, k] = (B @ V[:, :k], V[:, :k])
    best[damp, A] = (B, None)
    log(f'damp {damp}: solved')

u = uses(held)
f = [past(u, h) for h in SPEEDS]
x20 = past(u, 20.) - m
y = future(u, HALF)
scores = {'counts, half life 10': (f[1], (1 - 2.**(-1 / 10)))}
one = sum(f[i] * w[:, i] for i in range(4)) + w[:, 4]
boost = sum(w[:, i] * (1 - 2.**(-1 / h)) for i, h in enumerate(SPEEDS))
scores['own counts, four speeds'] = one, boost
for (damp, k), (B, V) in best.items():
    p = x20 @ B
    p = (p if V is None else p @ V.T) + ym
    b = B.diagonal() if V is None else (B * V).sum(1)
    b = b * (1 - 2.**(-1 / 20))
    # together with the own counts: the best mixture on a part of the training texts would be fairer than a fixed one
    for mix in (.5, 1.):
        scores[f'linear, rank {k}, damp {damp}, part {mix}'] = p * mix + one * (1 - mix), b * mix + boost * (1 - mix)
log('scores')
np.save('/content/held.npy', (r.view(-1, T, L, K)[held] - torch.arange(L)[None, None, :, None] * E).numpy().astype('u1'))
r1 = (r.view(-1, T, L, K)[held]).flatten(0, 1)
open('/content/held.bin', 'wb').write(r1.numpy().astype('<i4').tobytes())
subprocess.run('g++ -std=c++20 -O2 -pthread /content/lab/play.cpp -o /content/play', shell=True, check=True)
for name, (s, b) in scores.items():
    s = s.flatten(0, 1).numpy().astype('<f4')
    np.concatenate([np.broadcast_to(np.asarray(b, 'f4'), (1, A)), s]).astype('<f4').tofile('/content/score.bin')
    err = float(((torch.as_tensor(s).view_as(y) - y)**2).sum() / ((y - ym)**2).sum())
    out = subprocess.run(f'/content/play /content/held.bin /content/score.bin {len(r1)} {L} {K} {A}', shell=True,
                         capture_output=True, text=True).stdout.strip()
    log(f'{name:44s} left {err:.3f} | {out}')
