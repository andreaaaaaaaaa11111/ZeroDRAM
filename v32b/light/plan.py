"""Who gets lighter? Predicts the harm on every test text if only the experts lose bits that a profile hardly uses."""
import json, numpy as np, sys
from one import S, File, tap
from notes import TRAIN, TEST, T
f = File(S + '/t/hab/plain.zdram')
STEPS = {1.: (1., 0.)} | {float(k): tuple(v) for k, v in json.load(open('steps.json')).items() if float(k) > 1.3}
names = TRAIN + TEST
start = np.cumsum([0] + [len(T[k]) for k in names])
uses = np.zeros((len(names), f.layers, f.E - 1))
for l in range(f.layers):
    *_, row, expert, share = tap(l, f.D)
    k = np.searchsorted(start, row, 'right') - 1
    ok = expert < f.E - 1
    np.add.at(uses, (k[ok], l, expert[ok]), 1)
length = np.array([len(T[k]) for k in names])
low = f.entry['at'].reshape(f.layers, f.E)[:, :-1] & 16383
often = np.where(low > 0, 2.**((low - 16383) / 1024), 2.**-14)
size = f.entry['bytes'].reshape(f.layers, f.E)[:, :-1].astype(float)
if __name__ == '__main__': np.savez('uses.npz', uses=uses, often=often, size=size, length=length, names=names)
KL = dict(it3=.5283, en4=.9649, py3=.5781, cpp=.4178, ru2=.4436, zh2=.7363)


def ratio(profile, prior=300.):
    i = [names.index(k) for k in profile]
    c, n = uses[i].sum(0), length[i].sum()
    return (c + prior * often) / ((n + prior) * often)


def choose(r, target, steps=STEPS):
    """The step of every expert so that the experts have `target` of their bytes, with the least harm for this profile."""
    keys = sorted(steps)
    s, d = np.array([steps[k][0] for k in keys]), np.array([steps[k][1] for k in keys])
    lo, hi = 0., 1e4
    for _ in range(60):
        mu = (lo + hi) / 2
        best = np.argmin(r[..., None] * d + mu * s, -1)
        if (s[best] * size).sum() > target * size.sum():
            lo = mu
        else:
            hi = mu
    return best, keys


def harm(k, best, keys, steps=STEPS):
    d = np.array([steps[x][1] for x in keys])
    u = uses[names.index(k)] / often * size
    return (u * d[best]).sum() / (u * steps[1.5][1]).sum()


P = {'it+en+code': 'it1 it2 en1 en2 en3 py1 py2'.split(), 'it': ['it1', 'it2'], 'usual': []}
if __name__ == '__main__':
    for p, texts in P.items():
        r = ratio(texts) if texts else np.ones_like(often)
        print(f'profile {p}: parts of the uses, harm relative to that of step 1.5 for all, and predicted divergence')
        for target in (.9, .8, .7, .6, .5, .4, .3):
            best, keys = choose(r, target)
            whole = best == 0
            line = []
            for k in TEST:
                u = uses[names.index(k)]
                line.append('%s %.2f %.2f %.3f' % (k, (u * whole).sum() / u.sum(), harm(k, best, keys), harm(k, best, keys) * KL[k]))
            n = np.bincount(best.ravel(), weights=size.ravel(), minlength=len(keys)) / size.sum()
            print('  size %.2f: %s | %s' % (target, ' '.join('%g:%.2f' % (a, b) for a, b in zip(keys, n) if b > .004), ' | '.join(line)))
