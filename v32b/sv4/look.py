import sys, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/t/sv4')
import pt
S = pt.load('/private/tmp/claude-501/s/054643510231/scratchpad/t/sv4/sv4.pt')
print(type(S), len(S))
seen = {}
for k, v in S.items():
    n = k[0] if isinstance(k, tuple) else k
    seen.setdefault(n, []).append(v)
for n, v in seen.items():
    x = v[0]
    print(repr(n), len(v), getattr(x, 'shape', None), getattr(x, 'dtype', type(x)))
