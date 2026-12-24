"""Writes how often the experts are used into the file of a large model, which becomes version 7: often.py FILE TABLE.
TABLE: text, numbers as in zerodram.large.frequency (uint16, layers x experts) in hexadecimal, then their SHA-256."""
import hashlib
import struct
import sys

import numpy as np

from zerodram.convert import FIRST, HEADER, seal
from zerodram.large import MORE, checksum

path, table = sys.argv[1:]
digits, digest = open(table).read().split()
b = bytes.fromhex(digits)
assert hashlib.sha256(b).hexdigest() == digest
often = np.frombuffer(b, '<u2').astype('<i8')
with open(path, 'r+b') as f:
    head = f.read(FIRST)
    top = struct.unpack_from(HEADER, head)
    more = struct.unpack_from('<' + MORE, head, struct.calcsize(HEADER))
    print(top[:8], more)
    count, far, directory = top[4] * more[1], more[3], more[8]
    assert top[1] in (6, 7) and count == len(often)
    f.seek(directory)
    entries = np.frombuffer(f.read(16 * count), [('at', '<i8'), ('bytes', '<u4'), ('check', '<u4')]).copy()
    entries['at'] = entries['at'] // 16384 * 16384 + often
    f.seek(directory)
    f.write(entries.tobytes())
    f.seek(8)
    f.write(struct.pack('<i', 7))
seal(path, far, checksum)
