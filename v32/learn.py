"""learn.py MODEL MEMORY_MB SAVE TOKENS TEXT ...   Exact passes of 1,024 tokens. The mean result of every expert goes to SAVE, samples to ZD_DUMP_TO"""
import ctypes as C, os, sys, time
import numpy as np
import zerodram as zd
from zerodram import core
path, memory, save, count, texts = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5:]
os.environ['ZD_SIM'], os.environ['ZD_LEARN'] = '1000', '1'
dll = core.library(); dll.zd_shadow.argtypes = [C.c_void_p, C.c_char_p]
with zd.Model(path, 4, int(os.environ.get('LOCAL', zd.LOCAL)), memory * 1e6) as m:
    total = 0
    for t in texts:
        ids = m.encode(open(t, errors='replace').read())[:count]
        with m.session(len(ids) + 8) as s:
            for i in range(0, len(ids), 1024):
                t0 = time.perf_counter(); part = ids[i:i + 1024]; s.append(part); total += len(part)
                print(os.path.basename(t), len(part), 'tokens %.1f s' % (time.perf_counter() - t0), flush=True)
        v = np.zeros(5); dll.zd_shadow(v.ctypes.data, save.encode())
print(total, 'tokens')
