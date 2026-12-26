"""Which estimate of the uses is best? Expected harm on the test texts at the same size, for several estimates."""
import numpy as np, json
from plan import *
P7 = P['it+en+code']
i = [names.index(k) for k in P7]
c, n = uses[i].sum(0), length[i].sum()
steps = {1.: (1., 0.), 1.5: (.705, .948), 2.: (.547, 1.933), 2.5: (.414, 3.03), 3.: (.33, 4.169), 4.: (.209, 6.702), 6.: (.115, 10.671)}
keys = sorted(steps)
s, d = np.array([steps[k][0] for k in keys]), np.array([steps[k][1] for k in keys])


def alloc(r, target, sized):
    w = size / size.mean()
    lo, hi = 1e-9, 1e6
    for _ in range(80):
        mu = np.sqrt(lo * hi)
        best = np.argmin((r * (w if sized else 1))[..., None] * d + mu * w[..., None] * s, -1)
        if (s[best] * size).sum() > target * size.sum(): lo = mu
        else: hi = mu
    return best


def cost(k, best, sized):
    u = uses[names.index(k)] / often / length[names.index(k)]
    w = size if sized else 1
    return (u * w * d[best]).sum() / (u * w * d[1]).sum()


print('usual: min %.2g, quantiles %s; with 0: %.3f' % (often.min(), np.quantile(often, [.05, .25, .5, .75, .95]).round(5), (low == 0).mean()))
est = {'as before': (c + 300 * often) / ((n + 300) * often)}
for a in (.05, .1, .2, .4, 1.):
    est['gamma %.2f' % a] = (c + a) / (n * often + a)
for a in (.1, .2, .4):
    est['gamma %.2f and 3%% usual' % a] = .97 * (c + a) / (n * often + a) + .03
for sized in (True, False):
    for name, r in est.items():
        out = []
        for target in (.8, .65, .5):
            b = alloc(r, target, sized)
            out.append(' '.join('%s %.3f' % (k, cost(k, b, False)) for k in TEST))
        print('%s %-26s: %s' % ('harm*size' if sized else 'harm     ', name, ' | '.join(out)))
