"""Digest of the results of weight files. A file gives the same bits on every computer and with every option.

    bits.py MODEL.zdram ..."""
import hashlib
import sys

import numpy as np

import zerodram as zd


def digest(path, *options):
    """Of the hidden states after a prompt of 600 tokens and after 40 more, and of the best tokens with their scores."""
    out = hashlib.sha256()
    with zd.Model(path, *options) as m, m.session(640) as s:
        h = s.append(np.arange(600) * 7919 % 49109 % (m.vocab - 16) + 16)
        for _ in range(40):
            token, score = m.select(h, 4)
            for x in h, token, score:
                out.update(np.ascontiguousarray(x).tobytes())
            h = s.append(token[0, :1])
    return out.hexdigest()


if __name__ == '__main__':
    for path in sys.argv[1:]:
        print(digest(path), path)
