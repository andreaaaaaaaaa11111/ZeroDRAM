"""Checksums of lighter experts, to compare CPUs. No numpy: also for the Python of Rosetta."""
import ctypes as C, hashlib, os, sys, time
lib = C.CDLL(os.environ['ZERODRAM_LIBRARY'])
lib.zd_lighten.restype = C.c_int64
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
h, n, t = hashlib.sha256(), 0, 0
for name, D, H, sized in (('/t/tight/v4.expert', 4096, 2048, 1), ('/t/tight/deep.expert', 128, 64, 1), ('/t/tight/hybrid.expert', 128, 64, 0), ('/t/light/q0.expert', 2048, 512, 0), ('/t/light/q1.expert', 2048, 512, 0), ('/t/light/q2.expert', 2048, 512, 0)):
    b = open(S + name, 'rb').read()
    for step in (1., 1.5, 1.75, 2.5, 4., 8.):
        out = C.create_string_buffer(len(b) + (1 << 20))
        a = time.thread_time()
        k = lib.zd_lighten(C.c_int64(D), C.c_int64(H), sized, C.c_float(step), C.c_float(.5), b, C.c_int64(len(b)), out, C.c_int64(len(out)))
        if len(b) > 1e6: t, n = t + time.thread_time() - a, n + 3 * D * H
        h.update(b'%d ' % k + (out.raw[:k] if k > 0 else b''))
        if step in (1., 2.5): print(name.split('/')[-1], step, len(b), k)
print(h.hexdigest()[:16], '%.0f million weights per second' % (n / t / 1e6))
