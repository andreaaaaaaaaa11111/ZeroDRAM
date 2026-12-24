"""How many uses of experts a part of a model file covers, if it has those that are used most for their size.

    often.py FILE.zdram"""
import struct
import sys

import numpy as np

with open(sys.argv[1], 'rb') as f:
    h = f.read(320)
    layers, size, small = (struct.unpack_from('<q', h, at)[0] for at in (32, 88, 96))
    experts, top, far = struct.unpack_from('<3q', h, 256)
    at, = struct.unpack_from('<q', h, 304)
    f.seek(at)
    x = np.frombuffer(f.read(int(layers * experts) * 16), np.dtype([('place', '<i8'), ('bytes', '<u4'), ('check', '<u4')]))
often = x['place'] & (16384 - 1)
p = np.where(often > 0, 2. ** ((often - 16383) / 1024), 0)
b = x['bytes'].astype(float)
print(f'{layers} layers, {experts} experts, {top} for a token, file {size / 1e9:.1f} GB, experts {b.sum() / 1e9:.1f} GB, '
      f'uses per token {p.sum():.1f}, {(p * b).sum() / 1e9:.2f} GB')
order = np.argsort(-p / b)
c, u, v = b[order].cumsum(), p[order].cumsum(), (p * b)[order].cumsum()
for share in (.1, .2, .3, .4, .5, .6, .7, .75, .8, .85, .9, .95):
    k = np.searchsorted(c, share * b.sum())
    print(f'{share:4.0%} of the experts, {(size - b.sum() + c[k]) / 1e9:6.1f} GB of the file: {u[k] / u[-1]:7.2%} of the uses, '
          f'{u[-1] - u[k]:7.2f} missing per token = {(v[-1] - v[k]) / 1e6:7.1f} MB')
