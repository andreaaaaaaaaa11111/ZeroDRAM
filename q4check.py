"""Is q4net.py the same net as the one of the transformers library? Some layers with the real weights, on the CPU or a GPU.
PYTHONPATH=FOLDER_OF_THE_LIBRARY python q4check.py MODEL [LAYER ...]"""
import sys

import numpy as np
import torch

import q4net as q
from q4net import P, Files, Grams, Layer, Net, dev, fetch, log

files = Files(sys.argv[1])
c = files.config
n = P + 'layers.1.ple.ple_embedding.'
g = Grams(c)
for name, mine in (('layer_multipliers', g.factor), ('ngram_heads_vocab_sizes', g.prime), ('ngram_heads_offsets', g.first)):
    theirs = files(n + name).tolist()
    log(name, 'the same' if theirs == mine else f'OTHER: {theirs} instead of {mine}')

import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as m
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

log('transformers', transformers.__version__)
C = Qwen4MoeTextConfig(**c)
C._attn_implementation = 'eager'
T = 256
rng = np.random.default_rng(0)
ids = rng.integers(0, 200000, (2, T))
ids[0, 100] = ids[0, 130] = ids[1, 1] = g.eos
net = Net(c, T)
torch.manual_seed(0)


def close(a, b, what):
    a, b = a.float().cpu(), b.float().cpu()
    log(f'{what}: relative error {((a - b).square().sum() / b.square().sum()).sqrt():.2e}, rms {b.square().mean().sqrt():.4f}')


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.zeros(1)

    def forward(self, rows):
        self.rows = rows
        return fetch(files, rows.cpu().numpy()).to(dev).float()


old = m.nn.Embedding
first = files(P + 'embed_tokens.weight')[torch.as_tensor(ids)].to(dev).float()
H = first[:, :, None].expand(-1, -1, c['hc_count'], -1).clone()
rotary = m.Qwen4MoeTextRotaryEmbedding(C).to(dev)
where = torch.arange(T, device=dev).view(1, 1, -1).expand(3, 2, -1)
for i in [int(x) for x in sys.argv[2:]] or [0, 1, 3]:
    t = Layer(files, i).cuda()
    m.nn.Embedding = lambda *a, **k: Fake()
    with torch.device('meta'):
        l = m.Qwen4MoeTextDecoderLayer(C, i)
    m.nn.Embedding = old
    state = {k[len(f'{P}layers.{i}.'):]: files(k, dev).float() if 'ple_embedding' not in k else files(k, dev)
             for k in files.where if k.startswith(f'{P}layers.{i}.') and 'shard' not in k}
    print(l.load_state_dict(state, strict=False, assign=True))
    l = l.to(dev).eval()
    X = H.flatten(2).clone()
    kw = {}
    if i % 4 == 3:
        from transformers.masking_utils import create_compression_mask
        mask = create_compression_mask(config=C, inputs_embeds=first, attention_mask=None, cache=None)
    else:
        mask = None
    theirs = l(X, rotary(X, where), attention_mask=mask, ple_input_ids=torch.as_tensor(ids, device=dev))
    mine = H.clone()
    e = None
    if i + 1 in c['ple_layer_ids']:
        rows = g.rows(ids)
        r = l.ple.ple_embedding.ngram_embedding.rows.cpu().numpy()
        log('rows of the table', 'the same' if np.array_equal(r, rows) else f'OTHER at {np.argwhere(r != rows)[:10].tolist()}')
        e = fetch(files, rows)
    net.layer(i, t, mine, e)
    close(mine.flatten(2), theirs, f'layer {i}')
    close(mine.flatten(2) - H.flatten(2), theirs - H.flatten(2), f'layer {i}, what it adds')
    H = theirs.view_as(H).float()
with torch.device('meta'):
    e = m.Qwen4MoeTextGatedResidual(C, use_combine=False)
state = {k.split('hyper_connection_mixer.')[1]: files(k, dev).float() for k in files.where if 'hyper_connection_mixer' in k}
print(e.load_state_dict(state, strict=False, assign=True))
close(net.end({'hyper_connection_mixer.' + k.removesuffix('.weight'): v for k, v in state.items()}, H), e(H.flatten(2)), 'the end')
