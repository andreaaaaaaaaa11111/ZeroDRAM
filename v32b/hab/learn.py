"""learn.py MODEL NAME...: reads texts with ZD_LEARN, so that MODEL.uses knows them."""
import sys, time, numpy as np, zerodram as zd
T = np.load(sys.argv[2])
with zd.Model(sys.argv[1], 8, zd.LEARN, int(8e9)) as m:
    for k in sys.argv[3:]:
        t = time.time(); ids = [int(i) for i in T[k]]
        with m.session(len(ids) + 8) as s: s.append(ids)
        print(k, len(ids), round(time.time() - t, 1), 's', flush=True)
