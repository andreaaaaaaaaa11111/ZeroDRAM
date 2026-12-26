"""calib.py FOLDER MODEL OUT.npz TOKENS: mean, size and range of every input dimension, and how often every expert is used, from the original in
FP32. The texts are questions with answers of another model, eight of each kind, in the format of conversations of gpt-oss."""
import sys, time, warnings
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/big/oss/large')
argv, sys.argv = sys.argv, sys.argv[:1]
import gptoss as G, zerodram as zd
warnings.filterwarnings('ignore')
w = G.Weights(argv[1]); c = w.config; MOST = int(argv[4])
KIND = 'it en eu ru zh ar code math'.split(); texts, kinds = [], []
with zd.Model(argv[2], 2, 0, int(2e9)) as m:
    for n, k in enumerate(KIND):
        for i in range(8):
            q, a = open(f'{S}/t/kinds/{k}.{i}.txt').read().split('\n\n', 1)
            texts.append(np.concatenate([m.chat([dict(role='user', content=q)]), m.encode(a)])[:MOST]); kinds.append(n)
    np.savez(S + '/t/oss/chats.npz', **{f'{k}_{i}': np.concatenate([m.chat([dict(role='user', content=q)]), m.encode(a)])[:MOST]
        for k in KIND for i in (8, 9) for q, a in [open(f'{S}/t/kinds/{k}.{i}.txt').read().split('\n\n', 1)]})
size = [len(t) for t in texts]; print(len(texts), 'texts', sum(size), 'tokens', flush=True)
o = G.Original(w); L = c['num_hidden_layers']; later = np.concatenate([np.arange(n) > 0 for n in size]); kind = np.repeat(kinds, size)
out = {}
def add(name, x):
    y = x[later].astype('d'); out[name] = np.stack([y.mean(0), y.std(0), np.abs(y).max(0), np.quantile(np.abs(y[::7]), .99, 0)]).astype('f')
x = [w('model.embed_tokens.weight', t) for t in texts]; t0 = time.time(); counts = np.zeros((L, len(KIND), c['num_local_experts']))
real = o.w
for i in range(L):
    n1, n2 = (w(f'model.layers.{i}.{n}_layernorm.weight') for n in ('input', 'post_attention'))
    y = [o.unit(a) * n1 for a in x]; add(f'a{i}', np.concatenate(y))
    seen, W, b = [], w(f'model.layers.{i}.self_attn.o_proj.weight'), w(f'model.layers.{i}.self_attn.o_proj.bias')
    # the input of the last matrix: the same function with an identity instead of it
    class Eye:
        def __call__(s, name, rows=slice(None)): return np.eye(W.shape[1], dtype='f') if name.endswith('o_proj.weight') else np.zeros(W.shape[1], 'f') if name.endswith('o_proj.bias') else w(name, rows)
    o.w = Eye(); u = [o.attention(i, a) for a in y]; o.w = real
    u = np.concatenate(u); add(f'o{i}', u); z = np.concatenate(x) + u @ W.T + b
    y = o.unit(z) * n2; add(f'e{i}', y)
    best, more = o.experts(i, y)
    for k in range(len(KIND)): counts[i, k] = np.bincount(best[(kind == k) & later].ravel(), minlength=counts.shape[2])
    x = np.split(z + more, np.cumsum(size)[:-1])
    if i % 4 == 3: print('layer', i, '%.0f s' % (time.time() - t0), flush=True)
add('z', np.concatenate([o.unit(a) * w('model.norm.weight') for a in x]))
np.savez(argv[3], counts=counts, tokens=np.bincount(kind[later], minlength=len(KIND)), kinds=KIND, **out)
for p in 'aoe':
    v = np.stack([out[f'{p}{i}'] for i in range(L)]); s = np.sqrt((v[:, 0]**2 + v[:, 1]**2)); r = np.sqrt((s**2).mean(1))
    print(p, 'largest dim / mean size %.1f, its mean / spread %.1f, share of the energy in means %.2f, geometric mean of the spread / size %.2f' % (
        (s.max(1) / r).mean(), np.mean([abs(v[i, 0, k]) / v[i, 1, k] for i, k in enumerate(s.argmax(1))]), ((v[:, 0]**2).mean(1) / r**2).mean(), (np.exp(np.log(v[:, 1] + 1e-9).mean(1)) / r).mean()))
