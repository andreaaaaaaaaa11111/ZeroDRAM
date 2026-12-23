"""The difference of two files of the same length: patch.py make OLD NEW PATCH | patch.py apply FILE PATCH

A patch holds the changed pieces of 64 bytes, then the SHA-256 of both files. Applying it changes FILE in place, after a check
that it is the old one, and checks the result."""
import hashlib
import sys
import zlib

import numpy as np

PIECE, READ = 64, 1 << 26


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb', buffering=0) as f:
        while x := f.read(READ):
            h.update(x)
    return h.digest()


def make(old, new, out):
    places, data, at = [], [], 0
    a, b = hashlib.sha256(), hashlib.sha256()
    with open(old, 'rb', buffering=0) as f, open(new, 'rb', buffering=0) as g, open(out, 'wb') as o:
        while x := f.read(READ):
            y = g.read(len(x))
            assert len(x) == len(y), 'the files have different lengths'
            a.update(x), b.update(y)
            tail = -len(x) % PIECE
            p, q = (np.frombuffer(z + bytes(tail), 'u8').reshape(-1, PIECE // 8) for z in (x, y))
            which = np.flatnonzero((p != q).any(1))
            block = zlib.compress(which.astype('<u4').tobytes() + q[which].tobytes(), 1)
            o.write(np.array([at, len(which), len(block)], '<i8').tobytes() + block)
            at += len(x)
        assert not g.read(1), 'the files have different lengths'
        o.write(np.array([-1, at, 0], '<i8').tobytes() + a.digest() + b.digest())
    print('old', a.hexdigest(), 'new', b.hexdigest())


def apply(path, patch):
    with open(patch, 'rb') as p:
        p.seek(-64, 2)
        old, new = p.read(32), p.read(32)
        assert digest(path) == old, 'this is not the file that the patch belongs to'
        p.seek(0)
        with open(path, 'r+b', buffering=0) as f:
            while True:
                at, n, size = np.frombuffer(p.read(24), '<i8')
                if at < 0:
                    break
                x = zlib.decompress(p.read(int(size)))
                which, data = np.frombuffer(x[:4 * n], '<u4'), np.frombuffer(x[4 * n:], 'u1').reshape(-1, PIECE)
                f.seek(int(at))
                whole = bytearray(f.read(READ))
                view = np.frombuffer(whole, 'u1')
                full = np.zeros((len(whole) + PIECE - 1) // PIECE * PIECE, 'u1')
                full[:len(whole)] = view
                full.reshape(-1, PIECE)[which] = data
                f.seek(int(at))
                f.write(full[:len(whole)].tobytes())
    assert digest(path) == new, 'the result is wrong'
    print('done', new.hex())


if __name__ == '__main__':
    {'make': make, 'apply': apply}[sys.argv[1]](*sys.argv[2:])
