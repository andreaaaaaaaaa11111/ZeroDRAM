"""The texts in V4's tokens: answers written by Qwen4 (chat, 8 kinds), and natural ones. The last two answers of every kind and
some natural texts are for tests. Writes texts4.npz."""
import glob, os, sys
import numpy as np, zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
KIND = 'it en eu ru zh ar code math'.split()
out = {}
with zd.Model(S + '/t/four/m/deepseek-v4-flash.zdram', 3, 16, int(8e9)) as m, zd.Model(S + '/t/hab/plain.zdram', 3, 0, int(8.59e9)) as q:
    for k in KIND:
        for i, f in enumerate(sorted(glob.glob(f'{S}/t/kinds/{k}.*.txt'))):
            ask, answer = open(f).read().split('\n\n', 1)
            ids = m.chat([dict(role='user', content=ask), dict(role='assistant', content=answer)])
            out[f'{k}.{i}'] = np.array(ids, 'i4')
    T = np.load(S + '/t/dna/texts.npz')
    for k in T.files:
        out['n.' + k] = np.array(m.encode(q.decode(T[k])), 'i4')
    print(repr(m.decode(out['it.8'][:60])), repr(m.decode(out['it.8'][-30:])))
np.savez('texts4.npz', **out)
print({k: len(v) for k, v in out.items()})
