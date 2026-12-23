"""The whole net of the transformers library, layer by layer, next to q4net.py: on real texts, from its own results.
PYTHONPATH=FOLDER_OF_THE_LIBRARY python q4whole.py MODEL TEXTS.npz OLD_TOKENIZER [KIND=ROWS ...]"""
import sys

import numpy as np
import torch

import q4net as q
from q4net import P, Files, Grams, Net, compare, dev, fetch, loader, log, retell

import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as m
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

files = Files(sys.argv[1])
c = files.config
T = 1024
ids, names, exam = retell(sys.argv[2], sys.argv[3], sys.argv[1] + '/tokenizer-compat', T)
want = {k: int(v) for k, v in (x.split('=') for x in sys.argv[4:])} or {'mmlu': 2, 'code': 1, 'wiki': 1}
pick = [i for i, x in enumerate(names) if list(names[:i]).count(x) < want.get(x, 0)]
ids, names = ids[pick], names[pick]
log('transformers', transformers.__version__, 'texts', names.tolist())
C = Qwen4MoeTextConfig(**c)
C._attn_implementation = 'sdpa'
g = Grams(c)
rows = g.rows(ids)
table = fetch(files, rows)
net = Net(c, T)


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.zeros(1)

    def forward(self, rows):
        return fetch(files, rows.cpu().numpy()).to(dev).float()


old = m.nn.Embedding
first = files(P + 'embed_tokens.weight')[torch.as_tensor(ids).long()].to(dev).float()
theirs = first[:, :, None].expand(-1, -1, c['hc_count'], -1).clone()
mine = theirs.clone()
rotary = m.Qwen4MoeTextRotaryEmbedding(C).to(dev)
where = torch.arange(T, device=dev).view(1, 1, -1).expand(3, len(ids), -1)
error = lambda a, b: float((a - b).square().sum() / b.square().sum())
from transformers.masking_utils import create_compression_mask

for i, t in loader(files, c['num_hidden_layers']):
    m.nn.Embedding = lambda *a, **k: Fake()
    with torch.device('meta'):
        l = m.Qwen4MoeTextDecoderLayer(C, i)
    m.nn.Embedding = old
    p = f'{P}layers.{i}.'
    state = {}
    for k in files.where:
        if k.startswith(p) and 'shard' not in k:
            v = files(k, dev)
            state[k[len(p):]] = v if 'ple_embedding' in k else v.float()
    r = l.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in r.missing_keys if 'ngram_embedding' not in k]
    assert not missing and not r.unexpected_keys, r
    l = l.to(dev).eval()
    X = theirs.flatten(2).clone()
    mask = None
    if c['layer_types'][i] != 'linear_attention':
        mask = create_compression_mask(config=C, inputs_embeds=first, attention_mask=None, cache=None)
    out = torch.cat([l(X[r:r + 1], rotary(X[r:r + 1], where[:, r:r + 1]), attention_mask=mask,
                       ple_input_ids=torch.as_tensor(ids[r:r + 1], device=dev)) for r in range(len(X))]).view_as(theirs)
    step = theirs.clone()
    e = table if i + 1 in c['ple_layer_ids'] else None
    net.layer(i, t, step, e)
    net.layer(i, t, mine, e)
    each = [f'{error(mine[r], out[r]):.1e}' for r in range(len(ids))]
    log(f'layer {i}: rms {out.square().mean().sqrt():.3f}, largest {out.abs().max():.1f}, one step {error(step, out):.1e}, '
        f'chain {" ".join(each)}')
    theirs = out
    del l, state
with torch.device('meta'):
    e = m.Qwen4MoeTextGatedResidual(C, use_combine=False)
state = {k.split('hyper_connection_mixer.')[1]: files(k, dev).float() for k in files.where if 'hyper_connection_mixer' in k}
e.load_state_dict(state, strict=False, assign=True)
a = e(theirs.flatten(2))
b = net.end({'hyper_connection_mixer.' + k.removesuffix('.weight'): v for k, v in state.items()}, mine)
head = files('lm_head.weight', dev).float()
log('the library -> q4net.py: ' + compare(head, a, b, ids, names, exam))
