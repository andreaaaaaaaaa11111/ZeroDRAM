"""Size and harm of lighter experts for several steps, on some experts of three layers."""
import ctypes as C, numpy as np, time, json
from one import S, File, lib
from fast import run, numbers, f
rng = np.random.default_rng(3)
pick = [int(l * 257 + e) for l in (4, 20, 36) for e in rng.choice(256, 4, replace=False)]
out = {}
for step in (1.25, 1.5, 2., 2.5, 3., 4., 6.):
    size, old, err = 0, 0, []
    for e in pick:
        b = f.expert(e)
        c, _ = run(lib.zd_lighten, b, step)
        size, old = size + len(c), old + len(b)
        for part in 0, 1:
            x, y = numbers(b, part), numbers(c, part) * step
            err.append(((x - y)**2).mean())
    out[step] = (size / old, float(np.mean(err)))
    print('step %.2f: size x%.3f, harm %.3f, harm per size saved %.2f' % (step, size / old, np.mean(err), np.mean(err) / (1 - size / old)), flush=True)
json.dump(out, open('steps.json', 'w'))
