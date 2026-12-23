"""The divergence of every test text: rows.py KEEP MODEL TUNE (folder with rest.pt, for the table of the student)"""
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, '/content/zd2/large')
from compress import dev

k = torch.load(sys.argv[1], weights_only=False)
s = torch.load(f'{sys.argv[3]}/rest.pt', weights_only=False, mmap=True)['ends']
(h1, l1), (h2, l2) = [[x.to(dev).float() for x in y] for y in s]
tok, T = AutoTokenizer.from_pretrained(sys.argv[2]), k['test'].shape[1]
for r, name in enumerate(k['names'][:24]):
    x, y = (k[n][r * T:r * T + T].to(dev).float() for n in ('want', 'states'))
    p, q = ((x / x.square().mean(1, True).sqrt() * l @ h.T).log_softmax(-1) for x, h, l in ((x, h1, l1), (y, h2, l2)))
    kl = (p.exp() * (p - q)).sum(-1)
    text = [tok.decode(k['test'][r, a:a + 14]).replace('\n', ' ') for a in (0, 340, 680, 1000)]
    print(name, '%.3f' % kl.mean(), ' '.join('%.2f' % v for v in kl.view(8, -1).mean(1)), text)
