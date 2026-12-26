"""same.py MODEL MEMORY: checksum of the states and the chosen words of real texts, single tokens, pairs, eights and a long part."""
import sys, hashlib, numpy as np, zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
z = np.load(S + '/t/dna/texts.npz')
h = hashlib.sha256()
with zd.Model(sys.argv[1], 8, 0, int(float(sys.argv[2]))) as m:
    for t in ('it3', 'cpp', 'zh2'):
        ids = [int(i) for i in z[t]]
        s = m.session(1024); at = 0
        for c in (300, 1, 1, 1, 2, 8, 1, 3, 1, 1, 5, 1, 1, 1, 1, 1):
            x = np.array(s.append(ids[at:at + c]), np.float32); at += c
            h.update(x.tobytes()); a, b = m.select(x, 20); h.update(np.array(a).tobytes()); h.update(np.array(b).tobytes())
        s.close()
print(h.hexdigest()[:16])
