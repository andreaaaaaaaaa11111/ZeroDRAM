"""mix.py SECONDS REST THREADS:FASTS:CLASS:OTHERS:NAP ...: Qwen4 with so many threads in one class and the others in another one. Classes: b background,
u utility, d default, i user initiated, x interactive. NAP: ms after every token. MODEL, MEMORY from the environment."""
import ctypes, os, subprocess, sys, time
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/big/card/bench')
import zerodram as zd
from zerodram.core import library
lib, libc = library(), ctypes.CDLL(None)
def waits():
    x = (ctypes.c_double * 4)(); lib.zd_lab_waits(x); return list(x)
CLASS = dict(b=9, u=17, d=21, i=25, x=33)
M = os.environ.get('MODEL', os.path.expanduser('~/Library/Application Support/ZeroDRAM/models/qwen4-35b.zdram'))
heat = lambda: '/'.join(subprocess.run([S + '/t/heat'], capture_output=True, text=True).stdout.split()[:3])
import re
h = open(subprocess.run(['xcrun', '--show-sdk-path'], capture_output=True, text=True).stdout.strip() + '/usr/include/sys/resource.h').read()
b = h[h.index('struct rusage_info_v6 {'):]
NAMES = re.findall(r'uint64_t\s+(ri_\w+)', b[:b.index('};')])
class Use(ctypes.Structure): _fields_ = [('uuid', ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in NAMES] + [('more', ctypes.c_uint64 * 32)]
def use():
    r = Use(); assert libc.proc_pid_rusage(os.getpid(), 6, ctypes.byref(r)) == 0
    return {n: getattr(r, n) for n in NAMES}
class Base(ctypes.Structure): _fields_ = [('n', ctypes.c_uint32), ('d', ctypes.c_uint32)]
tb = Base(); libc.mach_timebase_info(ctypes.byref(tb)); NS = tb.n / tb.d
now, t00 = None, time.time()
for way in sys.argv[3:]:
    p = way.split(':') + ['99', 'u', 'b', '0'][len(way.split(':')) - 1:]
    n, fasts, a, o, nap = int(p[0]), int(p[1]), CLASS[p[2]], CLASS[p[3]], float(p[4])
    if now is None or now[0] != n:
        if now: now[1].close()
        now = (n, zd.Model(M, n or None, 0, int(float(os.environ.get('MEMORY', 8.59)) * 1e9)))
    m = now[1]
    ids = m.encode(open(S + '/big/card/README.it.md').read())
    time.sleep(float(sys.argv[2]))
    zd.power('cool'); lib.zd_lab_fasts(fasts, a, o)
    h0 = heat()
    with m.session(len(ids) + 8) as s:
        s.append(ids[:256])
        k = 0
        for i in range(80): m.select(s.append([ids[256 + k]])); k += 1
        t0, a, k0, w0 = time.perf_counter(), use(), k, waits()
        while time.perf_counter() - t0 < float(sys.argv[1]) and 256 + k < len(ids):
            m.select(s.append([ids[256 + k]])); k += 1
            if nap: time.sleep(nap / 1e3)
        t, b, w = time.perf_counter() - t0, use(), waits()
    d = {n: b[n] - a[n] for n in NAMES}
    j, c, pc = d['ri_energy_nj'] / 1e9, (d['ri_user_time'] + d['ri_system_time']) * NS / 1e9, (d['ri_user_ptime'] + d['ri_system_ptime']) * NS / 1e9
    print('%-14s %5.1f tok/s %5.1f W %4.0f mJ | cores: %.1f fast at %.2f GHz %.1f W, %.1f slow at %.2f GHz %.1f W | waits, cores: workers %.2f caller %.2f others %.2f, asleep %.2f | %s -> %s' % (way, (k - k0) / t, j / t, 1e3 * j / (k - k0),
          pc / t, d['ri_pcycles'] / max(pc, 1e-9) / 1e9, d['ri_penergy_nj'] / 1e9 / t, (c - pc) / t, (d['ri_cycles'] - d['ri_pcycles']) / max(c - pc, 1e-9) / 1e9, (d['ri_energy_nj'] - d['ri_penergy_nj']) / 1e9 / t, *[(y - x) / t for x, y in zip(w0, w)], h0, heat()), flush=True)
