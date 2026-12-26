"""V4: how much of the disk do experts need if those that a profile hardly uses are lighter? With the real sizes and popularity of its
experts, the choices of 768 tokens of an Italian text, and the size and harm of the steps measured on one expert."""
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
T = np.fromfile(S + '/t/v4/tr/table.f32', 'f4').astype('f8')
usual, size = T[:43 * 256].reshape(43, 256), T[43 * 256:].reshape(43, 256)
print('experts %.1f GB, mean %.2f MB, bits %.2f to %.2f, usual %.4f to %.3f, sum of a layer %.2f' % (
    size.sum() / 1e3, size.mean(), size.min() * 8e6 / (3 * 4096 * 2048), size.max() * 8e6 / (3 * 4096 * 2048), usual.min(), usual.max(), usual.sum(1).mean()))
pick = np.stack([np.fromfile(f'{S}/t/v4/tr/it/{l}.pick', 'i4').reshape(-1, 6 if (768 * 7 * 4 != 21504) else 7) for l in range(43)])
print('choices', pick.shape, pick.min(), pick.max())
n = pick.shape[1]
use = np.zeros((43, 256))
for l in range(43):
    v, c = np.unique(pick[l], return_counts=True)
    ok = (v >= 0) & (v < 256)
    use[l, v[ok]] = c[ok]
print('of a layer used by these tokens: %.0f experts' % (use > 0).sum(1).mean())
# How a step changes the bits: the expert that was measured has 1.92. Like for a Gaussian mixture the change is log2(step) for
# high rates; for low rates it is smaller. b1 = b0 * ratio(step) for b0 = 1.92, and b0 - k(step) for high ones.
steps = np.array([1, 1.5, 2., 2.5, 3., 4., 6.])
low = np.array([1, .480, .340, .234, .178, .096, .040]) / .912      # packed, 1.92 bits
bits = size * 8e6 / (3 * 4096 * 2048)
drop = 1.92 * (1 - low)                                            # bits that go away at 1.92; more of them are there for larger ones
drop2 = np.array([0, .85, 1.36, 1.76, 2.01, 2.37, 2.65])           # measured with Qwen4 at 3.0 bits
def after(b):
    t = np.clip((b - 1.92) / (3. - 1.92), 0, 1.3)[..., None]
    return np.maximum(b[..., None] - (drop + t * (drop2 - drop)), .05 * b[..., None])
new = after(bits) * 3 * 4096 * 2048 / 8e6                           # [43][256][steps] MB
harm = np.array([0, .95, 1.93, 3.03, 4.17, 6.7, 10.7])
def choose(ratio, most):
    lo, hi = 0., 1e6
    for _ in range(70):
        mu = np.sqrt(lo * hi) if lo else hi / 2
        k = np.argmin(ratio[..., None] * harm / harm[1] * 1. + mu * new / size[..., None], -1)
        got = np.take_along_axis(new, k[..., None], -1).sum()
        if got > most: lo = mu if mu > 1e-9 else 1e-9
        else: hi = mu
        if lo == 0 and hi < 1e-9: break
    return k
half = n // 2
def count(a, b):
    u = np.zeros((43, 256))
    for l in range(43):
        v, c = np.unique(pick[l, a:b], return_counts=True)
        ok = (v >= 0) & (v < 256); u[l, v[ok]] = c[ok]
    return u
first, second = count(0, half), count(half, n)
for name, train, m in (('uniform', None, 0), ('first half of the text', first, half)):
    r = np.ones((43, 256)) if train is None else (train + 300 * usual) / ((m + 300) * usual)
    for most in (100, 90, 80, 70, 60, 50, 40):
        k = choose(r, most * 1e3)
        got = np.take_along_axis(new, k[..., None], -1)[..., 0]
        w = second / usual * size  # like the harm of the file itself: sensitivity follows from how the bits were given
        print('%-22s experts %3d GB: whole %.2f, uses of whole ones %.2f, harm like that of step 1.5 for all x%.2f, read per use x%.2f | %s' % (
            name, got.sum() / 1e3, (size * (k == 0)).sum() / size.sum(), (second * (k == 0)).sum() / second.sum(),
            (w * harm[k]).sum() / (w * harm[1]).sum(), (second * got).sum() / (second * size).sum(), ' '.join('%g:%.2f' % (s, x) for s, x in zip(steps, np.bincount(k.ravel(), weights=size.ravel(), minlength=7) / size.sum()) if x > .004)))
