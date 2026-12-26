"""absent.py LOG: among the experts that are not in memory, how many of the needed ones could be foreseen, and at what price?"""
import sys, struct, numpy as np, warnings; warnings.filterwarnings('ignore')
raw = open(sys.argv[1], 'rb').read(); i = 0; G = {}; R = {}; M = {}; tok = -1
while i + 24 <= len(raw):
    k, a, b, n = struct.unpack_from('<4i', raw, i)
    if i + 24 + 4 * n > len(raw): break
    v = raw[i + 24:i + 24 + 4 * n]; i += 24 + 4 * n
    if k == 2 and a == 0: tok = tok + 1 if b == 1 else -1
    if tok < 0: continue
    if k == 10: R[tok, a] = np.frombuffer(v, 'f4')
    if k == 11: G[tok, a, b] = np.frombuffer(v, 'f4')
    if k == 12: M[tok, a] = np.frombuffer(v, 'i4') > 0
T = tok; L = 40; E = 256; K = 8; skip = .07
def picks(s):
    o = np.argpartition(-s, K)[:K]; e = np.exp(s[o] - s[o].max()); e /= e.sum(); return o[e >= skip]
def limit(s):
    q = np.partition(-s, K)[:K + 1]; q = -np.sort(q); e = np.exp(q[:K] - q[0]); return max(q[K], q[0] + np.log(skip * e.sum()))
P = {k: set(picks(v).tolist()) for k, v in R.items()}
need = sum(len([e for e in P[t, l] if not M[t, l][e]]) for t in range(40, T) for l in range(L) if (t, l) in P) / (T - 40)
print('%d tokens, needed and absent %.1f per token, taken %.1f' % (T, need, sum(len(P[t, l]) for t in range(40, T) for l in range(L) if (t, l) in P) / (T - 40)))
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 3):
    miss = {}; sig = {}; H = []
    for t in range(T):
        for l in range(L):
            if (t, l, i) not in G or (t, l) not in R: continue
            m = miss.get(l, np.zeros(E, 'f4')); g = G[t, l, i] + m; r = R[t, l]; s = sig.get(l, .4)
            if t >= 40:
                z = (g - limit(g)) / s; ab = ~M[t, l]; real = np.zeros(E, bool); real[list(P[t, l])] = True
                H.append(np.stack([z[ab], real[ab]], 1))
            d = r - g; miss[l] = m + d / 8; o = np.argpartition(-r, 10)[:10]; sig[l] = s + (np.sqrt(np.mean(d[o] ** 2)) - s) / 8
    H = np.concatenate(H); n = T - 40
    print('distance %d: ' % i + '  '.join('z>%g: %.1f read %.1f right' % (c, (H[:, 0] > c).sum() / n, H[H[:, 0] > c, 1].sum() / n) for c in (2, 1.5, 1, .5, 0, -.5, -1, -1.5, -2)))
    print('            part that is right by z: ' + ' '.join('%.1f:%.2f' % (a, H[(H[:, 0] >= a) & (H[:, 0] < a + .5), 1].mean()) for a in np.arange(-2, 3, .5)))
