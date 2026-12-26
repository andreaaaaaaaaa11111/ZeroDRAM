"""ital.py FOLDER OUT.npz: which experts of V4 Italian texts want, with all experts of the original: what is missing comes from the network and
stays. Then the last states of three Italian test texts (OUT.npz.test.npy). Goes on after failures of the network."""
import ctypes as C, os, sys, time
import numpy as np
os.environ.setdefault('ZD_ROWS', '4096')
import zerodram as zd
from zerodram.core import library
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
T = np.load(S + '/t/four/texts4.npz')
lib = library()
lib.zd_lab_counts.restype = None
def counts():
    a = np.zeros(43 * 257, 'u4')
    lib.zd_lab_counts(C.c_void_p(a.ctypes.data), C.c_int64(len(a)))
    return a.astype('i8')
out = dict(np.load(sys.argv[2])) if os.path.exists(sys.argv[2]) else {}
zd.power('cool')
def work():
    with zd.Model(sys.argv[1] + '/deepseek-v4-flash.zdram', int(os.environ.get('THREADS', 3)), 0, int(float(os.environ.get('MEMORY', 5.5)) * 1e9)) as m:
        page = np.array(m.encode(open(S + '/big/card/README.it.md').read()), 'i8')
        parts = dict(chat=[T[f'it.{i}'][:-2].astype('i8') for i in range(8)] + [page[:1100]],
                     page=[T['n.it1'].astype('i8'), T['n.it2'].astype('i8')])
        for k, ids in parts.items():
            if k in out: continue
            t, a = time.time(), counts()
            s = [m.session(1700) for _ in ids]
            zd.run(list(zip(s, ids)))
            for x in s: x.close()
            out[k], out['n.' + k] = (counts() - a).astype('i4'), sum(map(len, ids))
            np.savez(sys.argv[2], **out)
            print(time.strftime('%T'), k, out['n.' + k], 'tokens, %.0f s' % (time.time() - t), flush=True)
        ids = [T[k][:256].astype('i8') for k in ('it.8', 'it.9', 'n.it3')]
        t = time.time()
        s = [m.session(300) for _ in ids]
        np.save(sys.argv[2] + '.test.npy', np.stack(zd.run(list(zip(s, ids)))))
        print(time.strftime('%T'), 'test texts, %.0f s' % (time.time() - t), flush=True)
for i in range(200):
    try:
        work()
        break
    except zd.Error as e:
        print(time.strftime('%T'), 'again:', e, flush=True)
        time.sleep(10)
