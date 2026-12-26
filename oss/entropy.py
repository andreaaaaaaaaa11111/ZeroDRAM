"""How many bits the numbers of the experts of gpt-oss really need."""
import sys, numpy as np
S = __import__('os').environ['S']  # folder with the models and texts
sys.path.insert(0, S + '/big/oss/large')
import gptoss as G
w = G.Weights(S + '/t/hf/oss')
H = lambda c: (lambda p: -(p[p > 0] * np.log2(p[p > 0])).sum())(c / c.sum())
for layer, e in ((0, 0), (11, 5), (23, 9)):
    for n in 'gate_up_proj', 'down_proj':
        p = f'model.layers.{layer}.mlp.experts.{n}'
        b, s = w.raw(p + '_blocks', e), w.raw(p + '_scales', e)
        c = np.stack([b & 15, b >> 4], -1).reshape(*b.shape[:-1], 32) if b.ndim == 3 else None
        m = c & 7; sign = c >> 3
        k = np.bincount(m.ravel(), minlength=8); top = m.max(-1); size = np.bincount(m.ravel() + 0, minlength=8)
        # given the mean of the magnitudes of the block (8 classes): what an ideal adaptive code gets, with 3 bits for the class
        mean = m.mean(-1); cls = np.searchsorted(np.quantile(mean, np.arange(1, 8) / 8), mean)
        cond = sum((cls == j).mean() * H(np.bincount(m[cls == j].ravel(), minlength=8)) for j in range(8))
        print(layer, e, n, b.shape, 'bits: codes %.3f + sign %.3f' % (H(k), 1 - (m == 0).mean()), '| by class %.3f + %.3f' % (cond, 3 / 32), '| scales %.3f / 32' % H(np.bincount(s.ravel())), 'zeros %.3f' % (m == 0).mean(), 'top', np.round(np.bincount(top.ravel(), minlength=8) / top.size, 3))
