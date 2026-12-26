"""Runs the sample texts through the model; the lab engine writes what the experts get. States of the test texts are kept, too."""
import numpy as np, zerodram as zd, time, sys
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
T = np.load(S + '/t/dna/texts.npz')
TRAIN = 'it1 en1 py1 zh1 es it2 en2 de ru1 fr py2 ja1 pt en3 ko1 zh3 tr pl nl el'.split()
TEST = 'it3 en4 py3 cpp ru2 zh2'.split()
if __name__ == '__main__':
    t = time.time()
    H = {}
    with zd.Model(S + '/t/hab/plain.zdram', 8, 0, int(8.59e9)) as m:
        for k in TRAIN + TEST:
            ids = [int(i) for i in T[k]]
            with m.session(2048) as s:
                if k in TEST:
                    H[k] = np.concatenate([zd.run([(s, ids[a:a + 256])])[0] for a in range(0, len(ids), 256)])
                else:
                    s.append(ids)
            print(k, len(ids), '%.0f s' % (time.time() - t), flush=True)
    np.savez(S + '/t/light/states.npz', **H)
