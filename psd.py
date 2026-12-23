"""Why is the matrix of moments of the hidden units of an ordinary layer not positive? psd.py MODEL TEXTS.npz [layers]"""
import sys
import numpy as np, torch
sys.path.insert(0, '/content/zd5/large'); sys.path.insert(0, '/content/zd5/python')
import compress as c
f = c.Files(sys.argv[1]); ids = torch.as_tensor(np.load(sys.argv[2])['train'][:128, :1024]).long().cuda()
last = int(sys.argv[3]) if len(sys.argv) > 3 else 5
net = c.Net(f.config, 1024)
x = f('model.embed_tokens.weight').float()[ids.flatten()]

class Weighted(c.Sums):
    """The first mean with the weights, too."""
    def add(self, x, y, w=None):
        if self.x0 is None and len(x):
            w1 = w / w.sum()
            self.x0, self.y0 = w1 @ x, w1 @ y
        super().add(x, y, w)

for n, L in c.Loader(f, net, list(range(last))):
    new = torch.empty_like(x)
    P = 1 << 15
    for a in range(0, len(x), P):
        y = x[a:a + P]
        new[a:a + P] = y + net.attention(y / net.rms(y) * L.n1 @ L.A, L) @ L.O
    x = new
    r = net.rms(x)
    w = 1 / r[:, 0].square(); w *= r.square().mean()
    out = {}
    for name, kind, fast in ('as now', c.Sums, True), ('weighted', Weighted, True), ('exact', Weighted, False):
        torch.backends.cuda.matmul.allow_tf32 = fast
        m, most, add = kind(L.D.shape[1], 1), 0, []
        for a in range(0, len(x), P):
            v = c.gated(x[a:a + P] / r[a:a + P] * L.n2 @ L.m(0))
            most = max(most, v.abs().max().item())
            add.append(v @ L.D[0].float())
            m.add(v.clone(), v[:, :1].clone(), w[a:a + P])
        xx = m.moments()[0]
        d = xx.diagonal()
        s = torch.maximum(d, 1e-5 * d.mean() + 1e-20).sqrt()
        k = xx / s[:, None] / s
        torch.backends.cuda.matmul.allow_tf32 = False
        e = torch.linalg.eigvalsh(k.double()) if n == 2 else torch.linalg.eigvalsh(k)
        print(f'layer {n} {name}: largest hidden {most:.1f}, rms of states {r.min().item():.3f} {r.median().item():.3f} {r.max().item():.1f}, diagonal {d.min().item():.2e} {d.median().item():.2e} {d.max().item():.2e}, eigenvalues {e[0].item():.4f} … {e[-1].item():.1f}', flush=True)
    x = x + torch.cat(add)
