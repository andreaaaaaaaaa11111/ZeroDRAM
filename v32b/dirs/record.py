"""record.py MODEL TEXTS.npz KEYS N: one pass over texts, the lab library writes what the experts get into ZD_TAP."""
import os, sys, time
import numpy as np
import zerodram as zd
T = np.load(sys.argv[2])
keys = sys.argv[3].split(',')
N = int(sys.argv[4])
zd.power('cool')
t = time.time()
with zd.Model(sys.argv[1], int(os.environ.get('THREADS', 3)), int(os.environ.get('FLAGS', 0)), int(float(os.environ.get('MEMORY', 8.5)) * 1e9)) as m:
    ids = [np.asarray(T[k])[:N].astype('i8') for k in keys]
    s = [m.session(len(i) + 32) for i in ids]
    h = zd.run(list(zip(s, ids)))
    print(sum(map(len, ids)), 'rows, %.0f s' % (time.time() - t))
