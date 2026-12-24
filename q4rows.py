"""q4rows.py MODEL TEXTS.npz BOOK.npy: Grams.texts against the plain way, for a few rows of texts."""
import os, sys
import numpy as np, torch
sys.path[:0] = ['/content/zd/large', '/content/zd/python']
import qwen4 as q
files = q.Files(sys.argv[1]) if hasattr(q, 'Files') else q.parts_of(sys.argv[1])
g = q.Grams(files)
code = g.code(sys.argv[3])
data = np.load(sys.argv[2])
ids = next(data[k] for k in data.files if data[k].ndim == 2 and data[k].shape[1] >= 1024)[:2, :1024].astype('i8')
e = g.fetch(g.rows(ids))
plain = code.encode((e.float() / g.scale.view(-1, 1)).view(-1, 128).to(q.dev)).view(-1, 16, 24)
for lap in range(2):
    x, y = g.texts(ids, code, '/content/rowtest')
    print(torch.equal(x, e.view(-1, 16 * 128)), torch.equal(y, plain), x.shape, y.shape)
for f in os.listdir('/content'):
    if f.startswith('rowtest'): os.remove('/content/' + f)
