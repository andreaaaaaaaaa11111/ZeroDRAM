import json, numpy as np, zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
z = np.load(S + '/t/dna/texts.npz')
with zd.Model(S + '/t/hab/plain.zdram', 2, 0, int(1.5e9)) as m:
    out = {k: m.decode([int(i) for i in z[k]][:700]) for k in ('it3', 'en4', 'py3', 'cpp', 'ru2', 'zh2')}
json.dump(out, open(S + '/t/oss/words.json', 'w'))
for k, v in out.items(): print(k, len(v), repr(v[:60]))
