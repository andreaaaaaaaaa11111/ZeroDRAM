"""dna.py MODEL: are there experts for a language or a subject? Coverage of the uses in texts that the choice has not seen."""
import sys, numpy as np, struct
f = open(sys.argv[1], 'rb'); h = f.read(320); q = lambda at: struct.unpack_from('<q', h, at)[0]
L, E = q(32), q(256); N = E + 1; f.seek(q(304)); t = np.frombuffer(f.read(L * N * 16), 'u1').reshape(L, N, 16)
place = t[:, :, :8].copy().view('<i8')[..., 0]; size = t[:, :, 8:12].copy().view('<u4')[..., 0][:, :E].astype('f8')
often = np.exp2(((place & 16383)[:, :E] - 16383.) / 1024)                      # share of the uses in the sample texts
names = 'it1 it2 it3 en1 en2 en3 en4 es fr de pt ru1 ru2 ja1 ja2 ko1 ko2 zh1 zh2 zh3 py1 py2 py3 cpp tr pl'.split()
U = {}; Q = {}
for k in names:
    d = np.load('r.%s.npz' % k); p, w = d['pick'], d['share'].astype('f4'); l = d['layers']
    u = np.zeros((L, E)); v = np.zeros((L, E))
    for i, a in enumerate(l):
        ok = p[i] >= 0; np.add.at(u[a], p[i][ok], 1); np.add.at(v[a], p[i][ok], w[i][ok] ** 2)
    U[k] = u; Q[k] = v
lay = l; print(L, 'layers', E, 'experts, mean size %.2f MB' % (size.mean() / 1e6), 'all %.2f GB' % (size.sum() / 1e9), 'uses per token and layer %.2f' % (U['en1'].sum() / 1536 / len(lay)))
norm = lambda x: x / x.sum()
def cos(a, b): a, b = np.sqrt(a[lay]).ravel(), np.sqrt(b[lay]).ravel(); return a @ b / np.linalg.norm(a) / np.linalg.norm(b)   # Bhattacharyya
short = ['it1', 'it2', 'it3', 'en1', 'en2', 'en4', 'es', 'fr', 'de', 'ru1', 'ja1', 'ko1', 'zh1', 'zh2', 'py1', 'py3', 'cpp']
print('likeness of the uses\n     ' + ' '.join('%4s' % k for k in short))
for a in short: print('%4s ' % a + ' '.join('%4.2f' % cos(U[a], U[b]) for b in short))
print('distinct experts in 1,536 tokens, part of all: ' + ' '.join('%s %.2f' % (k, (U[k][lay] > 0).mean()) for k in short))
def cover(score, tests, frac):
    """Keeps the experts with the best score per byte until a part of the bytes is reached; the part of the uses in other texts that they serve."""
    s = (score[lay]).ravel(); b = size[lay].ravel(); o = np.argsort(-s); c = np.cumsum(b[o]) / b.sum(); keep = np.zeros(len(s), bool); keep[o[c <= frac]] = True; keep = keep.reshape(len(lay), E)
    return [float((U[k][lay] * keep).sum() / U[k][lay].sum()) for k in tests], [float((Q[k][lay] * keep).sum() / Q[k][lay].sum()) for k in tests]
mine = ['it1', 'it2', 'en1', 'en2', 'en3', 'py1', 'py2']; tests = ['it3', 'en4', 'py3', 'cpp', 'es', 'de', 'ru2', 'zh2', 'ja2', 'ko2']
prof = sum(norm(U[k]) for k in mine) / len(mine); glob = often / often.sum()
print('part of the bytes kept -> part of the uses served in unseen texts\n' + ' ' * 34 + ' '.join('%5s' % k for k in tests))
for frac in .4, .5, .6, .7, .8, .9:
    for name, s in (('sample texts of the file', glob), ('profile it+en+code', prof + .02 * glob)):
        a, b = cover(s, tests, frac); print('%.0f %% %-28s ' % (100 * frac, name) + ' '.join('%.3f' % x for x in a))
