"""Reads what torch.save has written, without torch: tensors become numpy arrays that stay in the file until they are needed."""
import collections, mmap, pickle, struct, zipfile
import numpy as np
KIND = dict(FloatStorage='<f4', HalfStorage='<f2', DoubleStorage='<f8', LongStorage='<i8', IntStorage='<i4', ShortStorage='<i2', CharStorage='i1',
            ByteStorage='u1', BoolStorage='?', BFloat16Storage='<u2')

def load(path):
    z = zipfile.ZipFile(path)
    names = {i.filename.split('/', 1)[1]: i for i in z.infolist()}
    f = open(path, 'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def start(i):  # of the bytes of an entry that is stored as it is
        assert i.compress_type == 0
        a, b = struct.unpack_from('<HH', m, i.header_offset + 26)
        return i.header_offset + 30 + a + b

    class Storage:
        def __init__(self, name): self.kind = KIND[name]

    def tensor(storage, offset, size, stride, *rest):
        kind, at, count = storage
        d = np.dtype(kind)
        x = np.frombuffer(m, d, count, at)
        if not count: return np.empty(size, d)
        return np.lib.stride_tricks.as_strided(x[offset:], size, [s * d.itemsize for s in stride], writeable=False)

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch._utils' and name == '_rebuild_tensor_v2': return tensor
            if module == 'torch' and name in KIND: return Storage(name)
            if (module, name) == ('collections', 'OrderedDict'): return collections.OrderedDict
            if module == 'torch' and name == 'Size': return tuple
            if module.startswith('numpy') and name in ('_reconstruct', 'ndarray', 'dtype', 'scalar', '_frombuffer', 'str_'):
                return getattr(np.core.multiarray, name) if name in ('_reconstruct', 'scalar') else getattr(np, name)
            raise pickle.UnpicklingError(f'{module}.{name}')
        def persistent_load(self, x):
            _, kind, key, _, count = x
            return kind.kind, start(names[f'data/{key}']), count
    return Reader(z.open(names['data.pkl'])).load()
