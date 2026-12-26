import sys, os
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
os.environ.setdefault('ZERODRAM_LIBRARY', S + '/big/lightbuild3/libzerodram.dylib')
sys.path[:0] = [S + '/t/sv4', S + '/t/four']
sys.argv = ['x']
import numpy as np, shares4 as H, alloc4 as A
a, b = H.there(), H.there(S + '/t/v4new/deepseek-v4-flash.zdram.part')
new = (b & ~a).reshape(43, 257)
print('new experts per layer', new.sum(1).tolist(), 'GB', (new.ravel() * A.size).sum() / 1e9)
print('missing now', (~b).sum(), 'GB', (~b * A.size).sum() / 1e9)
