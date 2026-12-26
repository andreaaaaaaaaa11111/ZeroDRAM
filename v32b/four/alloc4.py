"""The steps of slim.cpp for V4: the same table, worth and choice."""
import os, struct, sys
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/t/light')
from one import File
STEPS = np.array([1, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8])
KIND = 'it en eu ru zh ar code math'.split()
f = File(S + '/t/v4new/deepseek-v4-flash.zdram.part')
size = f.entry['bytes'].astype('f8')
usual = 2.**(((f.entry['at'] & 16383).astype('f8') - 16383) / 1024)
E = f.E
own = np.arange(len(size)) % E == E - 1
BASE = 114057232384 - size.sum()
W = 3. * f.D * f.H
bits = size * 8 / W
z = np.load(S + '/t/light/curves4.npz')
edges = [0, .75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.5, 5.5, 9]
B, Z, H = [], [], []
for lo, hi in zip(edges, edges[1:]):
    m = (z['bits'] >= lo) & (z['bits'] < hi)
    B.append(z['bits'][m].mean()); Z.append((z['r'][m][:, 1:, 1] / z['r'][m][:, :1, 1]).mean(0)); H.append(z['r'][m][:, 1:, 2].mean(0))
B, Z, H = np.array(B), np.array(Z), np.array(H)
at = lambda t, one: np.stack([np.full(len(bits), one)] + [np.interp(bits, B, t[:, j]) for j in range(8)], -1)
bytes_ = at(Z, 1.) * size[:, None] * .9057
harm = at(H, 0.)


def worth(shares, tokens, rest):
    """shares: [(share of the tokens for every expert, weight)]"""
    if not shares: return np.ones(len(size))
    s = sum(x * w for x, w in shares) / sum(w for _, w in shares)
    return (1 - rest) * (tokens * s + .3) / (tokens * usual + .3) + rest


def choose(value, total):
    """Steps for a file with so many bytes in all."""
    most, h = total - BASE, harm * value[:, None]
    lo, hi = 1e-15, 1e6
    def pick(mu):
        c = h + mu * bytes_ / size.mean()
        c[own, 1:] = np.inf
        k = c.argmin(-1)
        return k, np.take_along_axis(bytes_, k[:, None], -1).sum()
    for _ in range(80):
        mu = np.sqrt(lo * hi)
        if pick(mu)[1] > most: lo = mu
        else: hi = mu
    return pick(hi)[0].astype('u1')


def told(k, shares=None):
    """Mean harm for texts with these shares, 1: as all steps of 1.5."""
    s = usual if shares is None else shares
    r = np.where(own, 0, s / np.maximum(usual, 1e-9))
    return (r * np.take_along_axis(harm, k[:, None].astype(int), -1)[:, 0]).sum() / (r * harm[:, 1]).sum()


if __name__ == '__main__':
    print('experts %.1f GB, base %.2f GB, uses per token %.1f' % (size.sum() / 1e9, BASE / 1e9, usual[~own].sum()))
    for total in (90, 85, 80, 75, 70, 65, 60, 55, 50):
        k = choose(np.ones(len(size)), total * 1e9)
        print('%d GB: harm %.2f, uses that read x%.2f, steps %s' % (total, told(k), (usual * np.take_along_axis(bytes_, k[:, None].astype(int), -1)[:, 0])[~own].sum() / (usual * size)[~own].sum(),
              ' '.join('%g:%.2f' % (s, x) for s, x in zip(STEPS, np.bincount(k, weights=size, minlength=9) / size.sum()) if x > .004)))
