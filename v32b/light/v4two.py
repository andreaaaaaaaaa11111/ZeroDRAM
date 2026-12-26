"""Does a scale per column that fits better after the rounding bring something?"""
from v4one import *
for step in (1.5, 2., 3., 4.):
    c = run(b, step)
    for p, v in enumerate(x):
        q = numbers(c, p) * step
        e = ((v - q)**2).mean()
        s = (v * q).sum(0) / np.maximum((q * q).sum(0), 1e-9)
        e2 = ((v - q * s)**2).mean()
        t = (v * q).sum() / (q * q).sum()
        print('step %.1f matrix %d: harm %.3f, with one scale (%.3f) %.3f, one per column (%.3f to %.3f) %.3f; zeros %.2f' % (
            step, p, e, t, ((v - q * t)**2).mean(), s.min(), s.max(), e2, (q == 0).mean()), flush=True)
