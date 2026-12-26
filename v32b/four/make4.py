"""make4.py PREFIX [KIND,KIND..:GB ..]: steps of the experts of V4 for copies of these sizes, as slim.cpp chooses them. Without kinds: ':70'"""
import os, struct, sys
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
os.environ.setdefault('ZERODRAM_LIBRARY', S + '/big/lightbuild3/libzerodram.dylib')
sys.path.insert(0, S + '/t/four')
import alloc4 as A
def share(k):
    b = open(f'{S}/t/kinds/v4/{k}.zdram.uses', 'rb').read()
    _, _, n, t = struct.unpack_from('<8s2qd', b)
    return np.frombuffer(b, '<f4', n, 32).astype('f8') / t, t
def value(kinds):
    if not kinds: return np.ones(len(A.size))
    x = [share(k) for k in kinds]
    return A.worth([(s, 1.) for s, _ in x], sum(t for _, t in x), .4)
if __name__ == '__main__':
    for i, w in enumerate(sys.argv[2:]):
        kinds, gb = w.split(':')
        kinds = kinds.split(',') if kinds else []
        k = A.choose(value(kinds), float(gb) * 1e9)
        k.tofile(f'{sys.argv[1]}.{i + 1}')
        print('%d: %s GB for %s: harm usual %.2f, %s' % (i + 1, gb, kinds or 'all', A.told(k), ', '.join('%s %.2f' % (n, A.told(k, share(n)[0])) for n in 'it en code math ru zh'.split() if os.path.exists(f'{S}/t/kinds/v4/{n}.zdram.uses'))),
              ' '.join('%g:%.2f' % (s, x) for s, x in zip(A.STEPS, np.bincount(k, weights=A.size, minlength=9) / A.size.sum()) if x > .004))
