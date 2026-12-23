"""Writes the new checksum into files of large models that were made before: reseal.py FILE ..."""
import struct
import sys

from zerodram.convert import FIRST, HEADER, seal
from zerodram.large import MORE, checksum

for path in sys.argv[1:]:
    with open(path, 'rb') as f:
        far = struct.unpack_from('<' + MORE, f.read(FIRST), struct.calcsize(HEADER))[3]
    seal(path, far, checksum)
    print(path, far)
