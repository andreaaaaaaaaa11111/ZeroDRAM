"""The table of slim.cpp for the experts of V4, packed: sizes and harm of the steps at some numbers of bits."""
import numpy as np
z = np.load('curves4.npz')
bits, r = z['bits'], z['r']
size, harm = r[:, 1:, 1] / r[:, :1, 1], r[:, 1:, 2]
edges = [0, .75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.5, 5.5, 9]
B, Z, H = [], [], []
for lo, hi in zip(edges, edges[1:]):
    m = (bits >= lo) & (bits < hi)
    if m.sum() < 3: continue
    B.append(bits[m].mean()); Z.append(size[m].mean(0)); H.append(harm[m].mean(0))
f = lambda v, p: '{' + ', '.join((p % x).lstrip('0') + 'f' for x in v) + '}'
print('{' + f(B, '%.2f') + ',\n {' + ',\n  '.join(f(x, '%.3f') for x in Z) + '},\n {' + ',\n  '.join(f(x, '%.3f') for x in H) + '}}')
print(len(B), 'rows; packed / plain at step 1:', (r[:, 0, 1]).mean())
