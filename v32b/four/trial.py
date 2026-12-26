"""trial.py FOLDER_OF_THE_MODEL OUT.npy FLAGS: one pass of V4 for several variants (ZD_VARIANTS.1, ..) and the original, all with the
same texts. FLAGS 16: only what is on the disk. Then the answers are compared with those of the original."""
import json, os, sys, time
import numpy as np
V = 1
while os.path.exists(f"{os.environ['ZD_VARIANTS']}.{V}"): V += 1
TEXTS, N = os.environ.get('TEXTS', 'it.8 it.9 en.8 code.8 code.9 math.8 n.it3 n.en4 ru.8 zh.8').split(), int(os.environ.get('TOKENS', 128))
rows = V * len(TEXTS) * N
os.environ['ZD_ROWS'] = str(1 << int(np.ceil(np.log2(rows))))
import zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
T = np.load(S + '/t/four/texts4.npz')
ids = [T[k][:N].astype('i8') for k in TEXTS]
zd.power('cool')
soft = lambda s: s - np.log(np.exp(s - s.max(-1, keepdims=True)).sum(-1, keepdims=True)) - s.max(-1, keepdims=True)
with zd.Model(sys.argv[1] + '/deepseek-v4-flash.zdram', int(os.environ.get('THREADS', 3)), int(sys.argv[3]), int(float(os.environ.get('MEMORY', 8.5)) * 1e9)) as m:
    t = time.time()
    if os.path.exists(sys.argv[2]):
        h = np.load(sys.argv[2])
    else:
        s = [m.session(N + 32) for _ in range(V * len(TEXTS))]
        h = np.stack(zd.run([(s[v * len(TEXTS) + i], ids[i]) for v in range(V) for i in range(len(TEXTS))])).reshape(V, len(TEXTS), N, -1)
        np.save(sys.argv[2], h)
        for x in s: x.close()
    print('%d rows, %d variants, %.0f s' % (rows, V, time.time() - t), flush=True)
    kl, same, loss = (np.zeros((V, len(TEXTS), N)) for _ in range(3))
    for i in range(len(TEXTS)):
        for a in range(0, N, 32):
            p = [soft(m.scores(h[v, i, a:a + 32]).astype('f8')) for v in range(V)]
            for v in range(V):
                kl[v, i, a:a + 32] = (np.exp(p[0]) * (p[0] - p[v])).sum(-1)
                same[v, i, a:a + 32] = p[0].argmax(-1) == p[v].argmax(-1)
                to = ids[i][a + 1:a + 33]
                loss[v, i, a:a + len(to)] = -p[v][np.arange(len(to)), to]
np.savez(sys.argv[2][:-4] + '.kl.npz', kl=kl, same=same, loss=loss, texts=TEXTS)
print('%-10s' % 'text' + ' '.join('%22s' % ('variant %d' % v) for v in range(V)))
for i, k in enumerate(TEXTS + ['all']):
    x = slice(None) if k == 'all' else i
    print('%-10s' % k + ' '.join('KL %.3f same %3.0f%% %5.2f' % (kl[v, x][..., 8:].mean(), 100 * same[v, x][..., 8:].mean(), loss[v, x][..., 8:-1].mean()) for v in range(V)))
print('scores %.0f s' % (time.time() - t))
