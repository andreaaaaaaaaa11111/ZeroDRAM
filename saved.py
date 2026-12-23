"""The two ways to save a rounded matrix for the tuning are the same."""
import types

import torch

import tune
import zlab

r = torch.Generator().manual_seed(1)
E, k, n = 6, 64, 96
m = types.SimpleNamespace(q=torch.randint(-90, 91, (E, k, n), generator=r).short(), c=torch.rand(E, n, generator=r) * .01,
                          a=torch.rand(1, k, generator=r), zero=torch.rand(E, k, generator=r), b=torch.rand(E, n, generator=r))
old = dict(w=torch.stack([(q.float() * .25 * c).bfloat16() for q, c in zip(m.q, m.c)]), a=m.a, zero=m.zero, b=m.b)
for wide in (1, 3):
    m.q[0, 0, 0] *= wide
    old['w'] = torch.stack([(q.float() * .25 * c).bfloat16() for q, c in zip(m.q, m.c)])
    new = zlab.Matrix.saved(m)
    print(new['q'].dtype)
    half = lambda s, a, b: {x: y[a:b] if len(y) == E else y for x, y in s.items()}
    for x, y in ((old, new), ([half(old, 0, 3), half(old, 3, 6)], [half(new, 0, 3), half(new, 3, 6)])):
        a, b = tune.Weights(x, torch.bfloat16), tune.Weights(y, torch.bfloat16)
        assert (a.w == b.w).all() and (a.b.x == b.b.x).all() and (a.a == b.a).all() and (a.zero == b.zero).all()
print('the same')
