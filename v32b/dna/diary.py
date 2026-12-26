"""How soon do the uses of one person say better than the file which experts are needed? diary.py MODEL"""
import sys, numpy as np, struct
f = open(sys.argv[1], 'rb'); h = f.read(320); q = lambda at: struct.unpack_from('<q', h, at)[0]
L, E = q(32), q(256); N = E + 1; f.seek(q(304)); t = np.frombuffer(f.read(L * N * 16), 'u1').reshape(L, N, 16)
place = t[:, :, :8].copy().view('<i8')[..., 0]; size = t[:, :, 8:12].copy().view('<u4')[..., 0][:, :E].astype('f8')
low = (place & 16383)[:, :E]; often = np.where(low > 0, np.exp2((low - 16383.) / 1024), 0)
D = {k: np.load('r.%s.npz' % k) for k in 'it1 it2 it3 en1 en2 en3 en4 py1 py2 py3 cpp es de ru2'.split()}
lay = D['it1']['layers']
def count(k, a=0, b=1536):
    p = D[k]['pick'][:, a:b]; u = np.zeros((len(lay), E))
    for i in range(len(lay)): np.add.at(u[i], p[i][p[i] >= 0], 1)
    return u
def cover(score, k, frac, per=True):
    s = (score / size[lay] if per else score).ravel(); b = size[lay].ravel(); o = np.argsort(-s, kind='stable'); c = np.cumsum(b[o]) / b.sum(); keep = np.zeros(len(s), bool); keep[o[c <= frac]] = True
    u = count(k).ravel(); return (u * keep).sum() / u.sum()
prior = often[lay]
# the diary: pieces of the person's texts in turn
order = ['it1', 'py1', 'en1', 'it2', 'py2', 'en3', 'en2']; tests = ['it3', 'en4', 'py3', 'cpp', 'es', 'ru2']
piece = 128
def diary(tokens):
    u = np.zeros((len(lay), E)); done = 0; at = 0
    while done < tokens:
        for k in order:
            if done >= tokens: break
            n = min(piece, tokens - done); u += count(k, at, at + n); done += n
        at += piece
        if at >= 1536: break
    return u, done
for frac in (.4, .55, .7):
    print('%.0f %% of the bytes            ' % (100 * frac) + ' '.join('%5s' % k for k in tests))
    print('  the file                    ' + ' '.join('%.3f' % cover(prior, k, frac) for k in tests))
    for n in (100, 300, 1000, 3000, 10000):
        u, done = diary(n)
        for n0 in (30, 100, 300, 1000, 3000):
            print('  %5d tokens, file as %5d ' % (done, n0) + ' '.join('%.3f' % cover(prior * n0 + u, k, frac) for k in tests))
