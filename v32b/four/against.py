"""against.py MODEL.zdram KEEP.pt OUT.npz [ROW ..]: the answers of a V4 file for the test texts (1,024 tokens each) against those of the
original that was not compressed. What the original has said is in KEEP: its last states. FLAGS, THREADS, MEMORY, TOKENS from the environment."""
import ctypes, os, sys, time
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/t/sv4')
import pt
K = pt.load(sys.argv[2])
T, names, N = int(K['length']), [str(n) for n in K['names']], int(os.environ.get('TOKENS', 1024))
rows = [int(r) for r in sys.argv[4:]]
if not rows:
    for r, n in enumerate(names): print(r, n, end=' | ')
    print(); sys.exit()
os.environ['ZD_ROWS'] = str(1 << int(np.ceil(np.log2(len(rows) * N))))
import zerodram as zd
def renumbered(i, vocab, first=3, plain=128000):  # as in from_deepseek: three names come first in the original, the others after the plain tokens
    return np.where(i < first, plain - first + i, np.where(i < plain, i - first, i))
soft = lambda s: s - s.max(-1, keepdims=True) - np.log(np.exp(s - s.max(-1, keepdims=True)).sum(-1, keepdims=True))
unit = lambda x: x / np.sqrt(np.square(x).mean(-1, keepdims=True) + 1e-6)
zd.power(os.environ.get('POWER', 'cool'))
with zd.Model(sys.argv[1], int(os.environ.get('THREADS', 3)), int(os.environ.get('FLAGS', 0)), int(float(os.environ.get('MEMORY', 8.5)) * 1e9)) as m:
    ids = [renumbered(np.asarray(K['ids'][r * T:r * T + N]).astype('i8'), m.vocab) for r in rows]
    t = time.time()
    if os.path.exists(sys.argv[3] + '.npy'):
        h = np.load(sys.argv[3] + '.npy')
    else:
        s = [m.session(N + 32) for _ in rows]
        h = np.stack(zd.run(list(zip(s, ids))))
        np.save(sys.argv[3] + '.npy', h)
    print('%d rows, %.0f s' % (len(rows) * N, time.time() - t), flush=True)
    # the engine's state is the last state over its size, times a vector: that of the last normalisation
    x = np.stack([unit(np.asarray(K['original'][r * T:r * T + N]).astype('f8')) for r in rows])
    y = np.stack([unit(np.asarray(K['file'][r * T:r * T + N]).astype('f8')) for r in rows])
    norm = (h * y).sum((0, 1)) / (y * y).sum((0, 1))
    print('states against the simulation of the full file: median error %.4f' % np.median(((h - y * norm)**2).sum(-1) / ((y * norm)**2).sum(-1)))
    out = {}
    for i, r in enumerate(rows):
        v = []
        for a in range(0, N, 32):
            p, q, f = (soft(m.scores(z[i, a:a + 32].astype('f')).astype('f8')) for z in (x * norm, h, y * norm))
            to = ids[i][a + 1:a + 33]; k = np.arange(len(to))
            v.append(np.stack([(np.exp(p) * (p - q)).sum(-1), p.argmax(-1) == q.argmax(-1), (np.exp(p) * (p - f)).sum(-1), p.argmax(-1) == f.argmax(-1),
                               *(np.pad(-z[k, to], (0, len(p) - len(to)), constant_values=np.nan) for z in (p, q))]))
        out[f'{names[r]}.{r}'] = np.concatenate(v, 1)
np.savez(sys.argv[3], **out)
print('%-14s %28s %28s   loss' % ('text', 'this file: KL, same', 'the full file (simulated)'))
kinds = {}
for k, v in out.items(): kinds.setdefault(k.split('.')[0], []).append(v)
for k, v in [*kinds.items(), ('all', [x for v in kinds.values() for x in v])]:
    v = np.concatenate(v, 1)
    print('%-14s %14.4f %12.3f %15.4f %12.3f   %.4f -> %.4f' % (k, *v[:4].mean(1), *np.nanmean(v[4:], 1)))
