import sys, numpy as np, struct, warnings; warnings.filterwarnings('ignore')
f = open(sys.argv[1], 'rb'); h = f.read(320); q = lambda at: struct.unpack_from('<q', h, at)[0]
L, E = q(32), q(256); N = E + 1; f.seek(q(304)); t = np.frombuffer(f.read(L * N * 16), 'u1').reshape(L, N, 16)
place = t[:, :, :8].copy().view('<i8')[..., 0]; low = (place & 16383); size = t[:, :, 8:12].copy().view('<u4')[..., 0]
print('kind', q(8) if False else [q(8 * i) for i in range(6)], 'N', N)
print('low bits layer 5:', low[5, :12], '... shared', low[5, 256], ' size', size[5, :6], 'shared', size[5, 256])
names = 'it1 it2 it3 en1 en2 en3 en4 es fr de pt ru1 ru2 ja1 ja2 ko1 ko2 zh1 zh2 zh3 py1 py2 py3 cpp tr pl'.split()
U = np.zeros((L, E))
for k in names:
    d = np.load('r.%s.npz' % k); p = d['pick']
    for i, a in enumerate(d['layers']): np.add.at(U[a], p[i][p[i] >= 0], 1)
o = np.exp2((low[:, :E] - 16383.) / 1024)
print('sum of the shares per layer', o.sum(1)[:5].round(2))
def rank(x): return np.argsort(np.argsort(x))
for l in (0, 1, 5, 10, 20, 30, 38):
    print('layer', l, 'rank correlation of the file with the uses: %.2f' % np.corrcoef(rank(o[l]), rank(U[l]))[0, 1], ' size with uses %.2f' % np.corrcoef(rank(size[l, :E]), rank(U[l]))[0, 1])
# is there a shift between layers?
for d in range(-3, 4):
    c = [np.corrcoef(rank(o[l]), rank(U[l + d]))[0, 1] for l in range(4, 35)]; print('shift of layers', d, '%.3f' % np.mean(c))
