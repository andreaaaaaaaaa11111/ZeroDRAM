"""Why is the matrix of moments of the hidden units of a large ordinary layer not positive? psd.py MODEL TEXTS.npz"""
import sys
import numpy as np, torch
sys.path.insert(0, '/content/zd5/large')
import compress as c
f = c.Files(sys.argv[1]); ids = torch.as_tensor(np.load(sys.argv[2])['train'][:128, :1024]).long().cuda()
net = c.Net(f.config, 1024)
L = next(iter(c.Loader(f, net, [0])))[1]
x = f('model.embed_tokens.weight').float()[ids.flatten()]
out = {}
for fast in (True, False):
    torch.backends.cuda.matmul.allow_tf32 = fast
    m = c.Sums(L.D.shape[1], 1)
    for a in range(0, len(x), 1 << 15):
        y = x[a:a + (1 << 15)]
        y = y + net.attention(y / net.rms(y) * L.n1 @ L.A, L) @ L.O
        r = net.rms(y)
        v = c.gated(y / r * L.n2 @ L.m(0))
        if fast and a == 0:
            print('largest', v.abs().max().item(), 'usual', v.square().mean().sqrt().item(), 'median', v.abs().median().item(), 'rms of the states', r.min().item(), r.max().item())
        m.add(v, v[:, :1], 1 / r[:, 0].square() * r.square().mean())
    xx = m.moments()[0]
    out[fast] = xx
    d = xx.diagonal()
    print(fast, 'diagonal', d.min().item(), d.median().item(), d.mean().item(), d.max().item(), 'symmetric', (xx - xx.T).abs().max().item(), 'negative', (d < 0).sum().item())
    s = torch.maximum(d, 1e-5 * d.mean() + 1e-20).sqrt()
    n = xx / s[:, None] / s
    e = torch.linalg.eigvalsh(n)
    print(fast, 'eigenvalues', e[:3].tolist(), e[-3:].tolist())
print('difference', ((out[True] - out[False]).abs() / out[False].diagonal().sqrt()[:, None] / out[False].diagonal().sqrt()).max().item())
