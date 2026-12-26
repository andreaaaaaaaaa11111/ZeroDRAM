"""Do the variants of a pass equal the files with these experts? With a small model like V4."""
import os, subprocess, sys
import ctypes as C
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
sys.path.insert(0, S + '/big/card/tests')
import test_light as t, synthetic, zerodram as zd
from zerodram.core import library
box = S + '/t/four/small'
os.makedirs(box, exist_ok=True)
if not os.path.exists(box + '/a'):
    synthetic.deep(t.Path(box) / 'a', seed=3, dim=256, hidden=1024, ratios=(0, 4), positions=1200, calm=True)
for i, share in ((1, .8), (2, .55)) if len(sys.argv) > 1 else ():
    if os.path.exists(f'{box}/c{i}'): os.unlink(f'{box}/c{i}')
    f = t.File(box + '/a')
    own = f.entry['bytes'].sum()
    r = subprocess.run([S + '/big/cardbuild2/zerodram', 'light', box + '/a', f'{box}/c{i}', '--size', str((len(f.b) - own + share * own) / 1e6)], capture_output=True, text=True)
    assert not r.returncode, r.stderr
    g = t.File(f'{box}/c{i}')
    steps = []
    for e in range(len(f.entry)):
        x, y = f.expert(e), g.expert(e)
        steps.append(next(k for k, s in enumerate(t.STEPS) if (t.lighten(f, x, s) if k else x) == y))
    print('steps', np.bincount(steps))
    open(f'{box}/v.{i}', 'wb').write(bytes(steps))
rng = np.random.default_rng(1)
TEXT = [rng.integers(0, 256, 300) for _ in range(4)]
if len(sys.argv) > 1:
    want = []
    for name in 'a', 'c1', 'c2':
        with zd.Model(f'{box}/{name}', 3) as m:
            for x in TEXT:
                with m.session(400) as s: want.append(np.concatenate([zd.run([(s, x[a:a + 100])])[0] for a in range(0, 300, 100)]))
    np.save(box + '/want.npy', np.stack(want))
else:
    want = np.load(box + '/want.npy')
    for memory in 0, int(1.5e8):
        with zd.Model(box + '/a', 3, 0, memory) as m:
            s = [m.session(400) for _ in range(12)]
            got = np.stack(zd.run([(s[v * 4 + i], TEXT[i]) for v in range(3) for i in range(4)]))
            print('memory', memory, [bool((got[v * 4:v * 4 + 4] == want[v * 4:v * 4 + 4]).all()) for v in range(3)], np.abs(got[4:8] - got[:4]).max())
            for x in s: x.close()
