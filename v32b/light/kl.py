"""kl.py FILE ..: distance of the answers of other files from those of the plain one, on every third token of the test texts. What the
plain file says is kept, so it is computed once."""
import numpy as np, os, sys, time, zerodram as zd
MOST, EACH = int(os.environ.get('MOST', 512)), 3
THREADS = int(os.environ.get('THREADS', 3))
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/t/light')
from notes import TEST, T
zd.power('cool')


def logs(m, h):
    x = m.scores(np.ascontiguousarray(h, 'f')).astype('f')
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


rows = np.arange(0, MOST - 1, EACH)
keep = S + '/t/light/said.npy'
if not os.path.exists(keep):
    old = np.load(S + '/t/light/states.npz')
    with zd.Model(S + '/t/hab/plain.zdram', THREADS, 0, int(8.59e9)) as m:
        np.save(keep, np.concatenate([logs(m, old[k][rows[a:a + 32]]).astype('f2') for k in TEST for a in range(0, len(rows), 32)]))
said = np.load(keep, mmap_mode='r')
for path in sys.argv[1:]:
    t = time.time()
    with zd.Model(path, THREADS, 0, int(8.59e9)) as m:
        out, sums = [], np.zeros(5)
        for j, k in enumerate(TEST):
            ids = [int(i) for i in T[k]][:MOST]
            with m.session(2048) as s:
                h = np.concatenate([zd.run([(s, ids[a:a + 256])])[0] for a in range(0, len(ids), 256)])
            v = np.zeros(5)
            for a in range(0, len(rows), 32):
                r = rows[a:a + 32]
                p, q = said[j * len(rows) + a:][:len(r)].astype('f'), logs(m, h[r])
                want, n = np.asarray(ids)[r + 1], np.arange(len(r))
                v += [(np.exp(p) * (p - q)).sum(), -p[n, want].sum(), -q[n, want].sum(), (p.argmax(1) == q.argmax(1)).sum(), len(r)]
            sums += v
            out.append('%s %.4f' % (k, v[0] / v[4]))
        print('%s: KL %.4f, loss %.4f -> %.4f, same first word %.3f | %s | %.0f s' % (
            path.split('/')[-1], sums[0] / sums[4], sums[1] / sums[4], sums[2] / sums[4], sums[3] / sums[4], ', '.join(out), time.time() - t), flush=True)
