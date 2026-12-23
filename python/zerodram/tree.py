"""Weight trees: blocks of 4 inputs x 32 columns, each with the bits per weight that it needs. src/kernels.hpp describes
the formats and src/pack.cpp is the packer. This file makes the prefix codes of the coded storage."""
import numpy as np

from .core import library

LONGEST, SHAPES = 11, 4  # bits of the longest code word, number of codes
PANEL = np.dtype([('at', '<i8'), ('count', '<u2', (2, 8))])

# The 15 classes of a block: plain bits, number of the code. Compact files use 7 and more for blocks with two digits.
CLASSES = dict(
    compact=[(2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (5, 0), (5, 1),
             (7, 3), (8, 3), (10, 3)],
    exact=[(bits, code) for bits in range(2, 7) for code in range(3)])

# Shares of the four values of a pair of bits, from flat to steep, for codes without training.
TYPICAL = [.5, .33, .13, .04], [.65, .28, .06, .01], [.85, .13, .018, .002], [.95, .04, .008, .002]


def lengths(count, top=LONGEST):
    """Best prefix code with at most `top` bits (package-merge)."""
    n = len(count)
    share = np.asarray(count, 'd') + 1e-3 * (sum(count) + 1) / n
    single = sorted((x, (i,)) for i, x in enumerate(share))
    merged = single
    for _ in range(top - 1):
        pairs = zip(merged[0::2], merged[1::2])
        merged = sorted(single + [(a + b, i + j) for (a, i), (b, j) in pairs])
    out = np.zeros(n, 'u1')
    for _, items in merged[:2 * n - 2]:
        for i in items:
            out[i] += 1
    return out


def untrained(share):
    share, v = np.asarray(share), np.arange(256)
    return lengths(1e6 * share[v & 3] * share[v >> 2 & 3] * share[v >> 4 & 3] * share[v >> 6])


class Coder:
    """Codes and classes of one file. Without training they suit bell-shaped weights."""
    first = None

    def __init__(self, kind):
        self.classes = np.array([0] + [bits | code << 4 for bits, code in CLASSES[kind]], 'u1')
        if Coder.first is None:
            Coder.first = np.stack([untrained(p) for p in TYPICAL])
        self.lengths = Coder.first.copy()

    def train(self, trees, each=map, rounds=4):
        """trees: arguments of pack without the coder. Every block takes its cheapest class, then every code fits its
        blocks."""
        for _ in range(rounds):
            count = sum(each(lambda t: pack(*t, coder=self, count=True), trees))
            symbols = np.zeros((SHAPES, 256))
            for v in range(1, 16):
                symbols[self.classes[v] >> 4] += count[v]
            self.lengths = np.stack([lengths(x) if x.sum() else old for x, old in zip(symbols, self.lengths)])
        return self


def pack(w, compact, top=0, side=None, base=0, coder=None, count=False, size=False):
    """w [inputs, columns]: integers. side [panels, bytes]: what to put before every panel.

    Returns the bytes for file offset `base` and the directory, or the symbol counts, or the size."""
    w = np.ascontiguousarray(w, '<i2')
    k, n = w.shape
    address = lambda a: None if a is None else a.ctypes.data
    fixed = (address(w), k, n, (coder is not None) | 2 * compact, top, address(coder.lengths) if coder else None,
             address(coder.classes) if coder else None, address(side), 0 if side is None else side.shape[1])
    run = library().zd_pack
    symbols = np.zeros((16, 256), 'i8') if count else None
    total = run(*fixed, 0, None, None, address(symbols))
    if total < 0:
        raise ValueError('weights out of range')
    if count or size:
        return symbols if count else total
    out = np.empty(total, 'u1')
    directory = np.zeros(n // 32, '<i8' if coder else PANEL)
    if run(*fixed, base, address(out), address(directory), None) != total:
        raise ValueError('packing failed')
    return out, directory
