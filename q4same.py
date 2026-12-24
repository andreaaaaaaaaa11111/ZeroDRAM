"""Compares the two programs for Qwen4 layer by layer, with the same inputs. q4same.py MODEL TEXTS.npz [LAYERS]"""
import sys

import numpy as np
import torch

import q4net
import qwen4
from qwen4 import B, P, dev

torch.set_grad_enabled(False)
path, data, count = sys.argv[1], np.load(sys.argv[2]), int((sys.argv + [8])[3])
files = qwen4.Files(path)
c, T = files.config, 1024
ids = data['test'][[0, 20, 40, 60]]
rows = qwen4.Grams(files).rows(ids)
other = q4net.Grams(c).rows(ids)
print('rows of the n-grams', rows.shape, np.asarray(other).shape, (np.asarray(other).reshape(rows.shape) == rows).all())
e = qwen4.Grams(files).fetch(rows)
a, b = qwen4.Net(c, T), q4net.Net(c, T)
one = torch.as_tensor(ids, device=dev).long()
H = files(P + 'embed_tokens.weight')[one][:, :, None].expand(-1, -1, B, -1).float().clone()
far = lambda x, y: float((x - y).square().sum() / y.square().sum())**.5
theirs = q4net.loader(q4net.Files(path) if hasattr(q4net, 'Files') else files, count)
for (i, L), (j, t) in zip(qwen4.Loader(files, a, range(count)), theirs):
    assert i == j
    x = a.layer(L, H.flatten(0, 1).clone(), e.flatten(2).flatten(0, 1).to(dev).float() if L.K is not None else None)
    y = H.clone()
    b.layer(i, t, y, e if L.K is not None else None, {})
    x = x.view_as(y)
    print(i, 'recurrence' if L.linear else 'attention', 'n-grams' if L.K is not None else '', f'error {far(x, y):.2e}, of what the layer adds '
          f'{far(x - H, y - H):.2e}', 'by quarter of the text', ' '.join(f'{far(u, v):.1e}' for u, v in zip(x.chunk(4, 1), y.chunk(4, 1))))
    H = y
