"""Which step for which expert: the least harm for a profile, with a given size of all experts."""
import numpy as np
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
STEPS = np.array([1, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8])
BITS = np.array([.45, 1.31, 1.79, 2.23, 2.76, 3.27, 3.71, 4.43, 5.31])
SIZE = np.array([[.375, .357, .322, .302, .290, .275, .265, .264], [.273, .242, .153, .087, .063, .043, .036, .035],
                 [.448, .400, .283, .169, .116, .058, .032, .027], [.571, .515, .391, .237, .169, .081, .037, .026],
                 [.675, .606, .502, .358, .271, .146, .062, .035], [.741, .670, .584, .464, .372, .220, .096, .050],
                 [.779, .714, .642, .541, .452, .307, .150, .084], [.826, .768, .714, .629, .552, .426, .263, .162],
                 [.870, .815, .781, .707, .648, .545, .402, .296]])
HARM = np.array([[.328, .346, .390, .420, .445, .485, .539, .556], [.970, 1.050, 1.290, 1.522, 1.657, 1.828, 1.935, 1.954],
                 [1.048, 1.221, 1.660, 2.212, 2.635, 3.308, 3.887, 4.090], [1.041, 1.304, 1.904, 2.842, 3.529, 4.823, 6.087, 6.696],
                 [1.010, 1.398, 2.030, 3.142, 4.228, 6.559, 9.630, 11.522], [.992, 1.456, 2.098, 3.214, 4.590, 8.026, 13.557, 17.525],
                 [.999, 1.475, 2.091, 3.166, 4.675, 8.470, 16.561, 23.119], [.966, 1.471, 2.032, 3.094, 4.609, 8.618, 18.937, 31.045],
                 [.893, 1.481, 1.920, 3.028, 4.439, 8.317, 19.217, 34.843]])


def at(table, bits, one):
    """[experts][steps]"""
    return np.stack([np.full(bits.shape, one)] + [np.interp(bits, BITS, table[:, j]) for j in range(table.shape[1])], -1)


def alloc(share, usual, size, weights, target, plain=True):
    """share, usual: parts of the tokens that use an expert, for a profile and as the file says. size: bytes. target: bytes of all.
    Returns the index of a step for every expert."""
    bits = size * 8 / weights
    s, h = at(SIZE, bits, 1.) * size[..., None], at(HARM, bits, 0.) * (share / usual)[..., None]
    if not plain:
        h = h * size[..., None] / size.mean()
    lo, hi = 1e-12, 1e6
    for _ in range(90):
        mu = np.sqrt(lo * hi)
        k = np.argmin(h + mu * s / size.mean(), -1)
        if np.take_along_axis(s, k[..., None], -1).sum() > target:
            lo = mu
        else:
            hi = mu
    return np.argmin(h + hi * s / size.mean(), -1), s, h


def blend(count, tokens, usual, alpha=.3, rest=.03):
    """What is known from so many tokens, for experts as usual as the file says."""
    return usual * ((1 - rest) * (count + alpha) / (tokens * usual + alpha) + rest)
