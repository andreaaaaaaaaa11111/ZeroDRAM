"""dump.py MODEL MEMORY_MB TOKENS TEXT: one exact pass, the engine writes the scores to ZD_SCORES"""
import ctypes as C, sys, numpy as np, zerodram as zd
from zerodram import core
dll = core.library()
with zd.Model(sys.argv[1], 4, zd.LOCAL, float(sys.argv[2]) * 1e6) as m:
    ids = m.encode(open(sys.argv[4]).read())[:int(sys.argv[3])]; n = len(ids)
    with m.session(n + 8) as s:
        lanes, x, before = (core.Lane * n)(), np.empty((n, m.dim), 'f'), np.arange(-1, n - 1, dtype='i4'); before[0] = -2
        for j, t in enumerate(ids): lanes[j] = core.Lane(s.h, int(t), x[j:].ctypes.data)
        core.check(dll.zd_run_tree(lanes, before.ctypes.data, n))
    print(n, 'tokens')
