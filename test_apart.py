"""zlab.apart against fits that really leave out a text."""
import torch

import zlab
from zlab import apart, dev, fit

g = torch.Generator(dev).manual_seed(0)
rand = lambda *s: torch.randn(*s, device=dev, generator=g)
k, m, texts = 48, 5, 30
text = torch.repeat_interleave(torch.arange(texts, device=dev), torch.randint(1, 90, (texts,), device=dev, generator=g))
n = len(text)
topic = rand(texts, 3, k)
x = rand(n, k) * torch.linspace(.1, 2, k, device=dev) + (rand(n, 1, 3) @ topic[text])[:, 0] + 1
W0 = rand(k, m)
y = x @ (W0 + .1 * rand(k, m)) + .5 * rand(n, m) + 3
w = rand(n).abs() + .1
for pull in .03, .3:
    def solve(on):
        q = w * on
        mx, my = q @ x / q.sum(), q @ y / q.sum()
        a, b = x - mx, y - my
        xx, xy = (a.T * q) @ a / q.sum(), (a.T * q) @ b / q.sum()
        # the same ridge as with all texts
        W, _, U = fit(xx[None], xy[None], W0[None], pull, pull)
        return W[0], U[0], mx, my
    W, U, mx, my = solve(torch.ones(n, device=dev))
    fitted = (x - mx) @ W + my
    out = torch.empty_like(y)
    for at, v in apart(text, lambda at: (x[at], w[at], y[at], fitted[at], fitted[at]), mx, U, w.sum(), w.sum(), 300):
        out[at] = v
    true = torch.empty_like(y)
    for t in range(texts):
        W, _, a, b = solve((text != t).float())
        true[text == t] = ((x - a) @ W + b)[text == t]
    e = lambda v: ((v - y).square().sum(1) * w).sum().item() / w.sum().item()
    print(f'pull {pull}: error of the fit {e(fitted):.4f}, without the text {e(true):.4f}, estimated {e(out):.4f}, '
          f'distance {(out - true).square().mean().sqrt().item():.4f}')
