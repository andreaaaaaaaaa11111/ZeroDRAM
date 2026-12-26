"""check3.py FOLDER FILE TEXTS.npz NAMES..: the divergence in the prompt and in the answer of conversations, and the loss of both."""
import sys, time, warnings, numpy as np
S = __import__('os').environ['S']  # folder with the models and texts
sys.path.insert(0, S + '/big/oss/large'); warnings.filterwarnings('ignore')
import gptoss as G, zerodram as zd
w = G.Weights(sys.argv[1]); o = G.Original(w); keep = S + '/t/oss/want.npz'
with np.load(sys.argv[3]) as t: texts = {k: t[k] for k in sys.argv[4:]}
import os
if os.path.exists(keep) and set(np.load(keep)) >= set(texts): want = [np.load(keep)[k] for k in texts]
else: want = o.run(list(texts.values())); np.savez(keep, **dict(zip(texts, want)))
soft = lambda s: (lambda q: q - np.log(np.exp(q).sum(1, keepdims=True)))(s.astype('d') - s.max(1, keepdims=True))
tot = np.zeros((2, 5))
with zd.Model(sys.argv[2], 6, 0, int(6e9)) as m:
    say = m.encode('<|message|>', special=True)[0]
    for (k, t), h in zip(texts.items(), want):
        with m.session(len(t)) as s: got = np.concatenate([zd.run([(s, t[a:a + 128])])[0] for a in range(0, len(t), 128)])
        end = int(np.flatnonzero(t == say)[-1]) if (t == say).any() else 0; v = np.zeros((2, 5))
        for a in range(0, len(t) - 1, 32):
            b = min(a + 32, len(t) - 1); p, q = soft(o.scores(h[a:b])), soft(m.scores(got[a:b])); n = np.arange(b - a); y = t[a + 1:b + 1]
            x = np.stack([(np.exp(p) * (p - q)).sum(1), p.argmax(1) == q.argmax(1), -p[n, y], -q[n, y], np.ones(b - a)], 1); part = (np.arange(a, b) >= end).astype(int)
            for j in (0, 1): v[j] += x[part == j].sum(0)
        tot += v; print('%-9s' % k, ' | '.join('%s KL %.4f same %.3f loss %.3f -> %.3f (%d)' % ((name,) + tuple(v[j, :4] / max(1, v[j, 4])) + (v[j, 4],)) for j, name in enumerate(('prompt', 'answer'))), flush=True)
print('%-9s' % 'all', ' | '.join('%s KL %.4f same %.3f loss %.3f -> %.3f (%d)' % ((name,) + tuple(tot[j, :4] / max(1, tot[j, 4])) + (tot[j, 4],)) for j, name in enumerate(('prompt', 'answer'))))
