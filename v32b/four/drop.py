"""drop.py GB: gives so much of my V4 cache back to the disk: the experts that are used least. Only for the .part in my own folder."""
import fcntl, os, struct, sys
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
os.environ.setdefault('ZERODRAM_LIBRARY', S + '/big/lightbuild3/libzerodram.dylib')
free = float(sys.argv[1]) * 1e9; sys.argv = ['x']
sys.path[:0] = [S + '/t/sv4', S + '/t/four']
import numpy as np, alloc4 as A, shares4 as H
path, unit, total = S + '/t/v4new/deepseek-v4-flash.zdram.part', 16384, 114057232384
here = H.there(path)
at = (A.f.entry['at'] & (1 << 43) - 16384).astype('i8'); end = at + A.f.entry['bytes'].astype('i8')
order = np.argsort(A.usual / A.size)
n = got = 0
with open(path, 'r+b') as f:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    size = os.path.getsize(path); top = -(-total // unit) * unit
    f.seek(top); bits = np.unpackbits(np.frombuffer(f.read(size - unit - top), 'u1'), bitorder='little').copy()
    for e in order:
        if got >= free: break
        if not here[e] or A.own[e]: continue
        a, z = at[e] // unit, -(-end[e] // unit)
        bits[a:z] = 0
        fcntl.fcntl(f, 99, struct.pack('<IIqq', 0, 0, int(a) * unit, int(z - a) * unit))  # F_PUNCHHOLE
        got += (z - a) * unit; n += 1
    f.seek(top); f.write(np.packbits(bits, bitorder='little').tobytes()); f.flush(); os.fsync(f.fileno())
print('%d experts, %.1f GB' % (n, got / 1e9))
