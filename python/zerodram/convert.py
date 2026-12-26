"""The weight file (format 5), and exact files from the INT8 ONNX export of a small Llama-type model (tested: SmolLM2
135M and 360M). The integers of the export are not changed: every matrix is read back through the C decoder and compared
with the source. The tokenizer of the release (tokenizer.json, tokenizer_config.json) becomes part of the file. See
docs/format.md."""
import hashlib
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .tree import PANEL, Coder, pack

NAMES = 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'

# The structs Header and Layer of src/model.hpp
HEADER = '<8s12q' + 'q2f' + '10q2f2i32s'
DIGEST = struct.calcsize(HEADER) - 32  # position of the checksum
LAYER = '<' + 'q2f' * 4 + '2q7fi'
VECTORS = 'n1', 'z1', 'n2', 'z2', 'ao', 'zo', 'zd'  # of a compact layer, in the order of the file
FIRST = 4096  # position of the first item
MAGIC, VERSION = b'ZDARBOR\0', 5


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def seal(path, end=None, checksum=None):
    """Writes the checksum into the header of a finished file. Large models: of its part up to end, from the checksums of
    every mebibyte."""
    with open(path, 'r+b') as f:
        top = bytearray(f.read(FIRST))
        top[DIGEST:DIGEST + 32] = bytes(32)
        h, size = hashlib.sha256(top), 1 << 20
        while block := f.read(size - f.tell() % size if end is None else min(size - f.tell() % size, end - f.tell())):
            h.update(struct.pack('<I', checksum(block)) if checksum else block)
        f.seek(DIGEST)
        f.write(h.digest())


def rotary(positions, theta):
    """Cosine and sine [2, positions, 32]. For theta 1e5 a table of last-bit corrections reproduces ONNX Runtime."""
    speed = (1 / (np.float32(theta)**(np.arange(0, 64, 2, dtype='f') / np.float32(64)))).astype('f')
    angle = (np.arange(positions, dtype='f')[:, None] * speed[None]).astype('f').astype('d')
    t = np.stack([np.cos(angle).astype('f'), np.sin(angle).astype('f')])
    if theta == 1e5:
        fix = np.load(Path(__file__).with_name('rotary.npz'))['ulp']
        n = min(positions, fix.shape[1])
        t.view('i4')[:, :n] += fix[:, :n]
    return t


def base(speed):
    """The base of a rotary embedding from the speeds of its 32 pairs."""
    theta = float(np.round(float(speed[-1])**(-64 / 62)))
    need(np.allclose(speed, theta**(-np.arange(0, 64, 2) / 64), rtol=1e-5, atol=0), 'unsupported rotary embedding')
    return theta


# Writing


class File:
    """Writes one weight file. The layout is described in src/model.hpp."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, 'wb')
        self.at = FIRST
        self.small = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.f.close()

    def put(self, a, align=64):
        """Writes an item and returns its position."""
        a = np.frombuffer(a, 'u1') if isinstance(a, bytes) else np.ascontiguousarray(a)
        start = (self.at + align - 1) // align * align
        self.f.seek(start)
        self.f.write(memoryview(a).cast('B'))
        self.at = start + a.nbytes
        return start

    def trees(self, trees, fronts, kind, small, jobs=4):
        """Writes all weight matrices, the token table first, then those of the layers in the order of their use.

        trees: arguments of pack. fronts: the vectors of every layer, written before its first matrix. Returns the
        positions of the directories (one per matrix), of the codes, and of the vectors. Everything else follows after
        them."""
        directories, vectors = [], []
        with ThreadPoolExecutor(jobs) as pool:
            coder = Coder(kind).train(trees, pool.map) if small else None
            for i, (data, directory) in enumerate(pool.map(lambda t: pack(*t, coder=coder), trees)):
                if i % 4 == 1:
                    vectors.append(self.put(fronts[i // 4]))
                at = self.put(data, 16)
                if small:
                    directory = directory + at
                else:
                    directory['at'] += at
                directories.append(directory)
        self.at = self.small = (self.at + 63) // 64 * 64
        directories = [self.put(d.view('u1')) for d in directories]
        codes = self.put(np.concatenate([coder.lengths.ravel(), coder.classes])) if small else 0
        return directories, codes, vectors

    def finish(self, compact, small, shape, theta, head, layers, text=None, note=None):
        """shape: dim, hidden, kv heads, heads, vocab, positions. head: positions of items and numbers for the header.
        layers: dicts with m (position, unit of the scales, unit of the biases of the four matrices), front, cache,
        scales."""
        head, positions = dict(head), shape[-1]
        if compact:  # the turn of a position is the sum of two turns
            t = rotary(128 * (positions + 127) // 128, theta)[:, np.r_[:128, :positions:128]]
            head.update(cos=self.put(t[0]), sin=self.put(t[1]))
        head['layer'] = self.put(b''.join(
            struct.pack(LAYER, *(x for m in l['m'] for x in m), l['front'], l.get('cache', 0),
                        *l.get('scales', [1] * 7), 0) for l in layers))
        if text:
            head['text'] = self.put(text)
        if note:
            b = json.dumps(note, ensure_ascii=False).encode()
            head['note'] = self.put(struct.pack('<I', len(b)) + b)
        if not compact:  # the last item: with a memory limit only its beginning is read
            n = (positions + 15) // 16
            head['turn'] = self.put(rotary(16 * n, theta).reshape(2, n, 16, 32).transpose(1, 0, 3, 2), 16384)
        size = (self.at + 1024 + 4095) // 4096 * 4096  # room for reads beyond the last item
        items = 'codes', 'place', 'norm', 'input', 'cos', 'sin', 'turn', 'layer', 'text', 'note'
        self.f.truncate(size)
        self.f.seek(0)
        self.f.write(struct.pack(HEADER, MAGIC, VERSION, compact, int(small), len(layers), *shape, size, self.small,
                                 *head['table'], *(head.get(k, 0) for k in items), head.get('scale', 1), 1e-5,
                                 head.get('zero', 0), 0, bytes(32)))
        self.f.flush()
        seal(self.path)
        return size


def lift(*x):
    """The power of two that brings the largest of some numbers near the end of the range of half precision. Below 2^-14
    these have less than 11 digits: without this, small numbers next to a large one would lose theirs."""
    most = max(float(np.abs(a).max()) for a in x)
    return 2.**(14 - np.floor(np.log2(most))) if most else 1.


def halves(x):
    """Half precision numbers and their unit."""
    up = lift(x)
    return (np.asarray(x, 'd') * up).astype('<f2'), 1 / up


def squares(q):
    """The squares of the lengths of the columns of whole numbers."""
    return sum((q[a:a + 64].astype('i8')**2).sum(0) for a in range(0, len(q), 64)).astype('d')


def norms(q, unit=1.):
    """Lengths of the columns in half precision, never too small."""
    x = np.sqrt(squares(q)) * (1 + 2**-50) / unit
    n = x.astype('<f2')
    return np.where(n.astype('d') < x, np.nextafter(n, np.float16(np.inf)), n).astype('<f2')


def side(*columns):
    """The numbers of the columns, 32 of every kind, as bytes [panels, bytes]."""
    return np.concatenate([c.reshape(len(c) // 32, 32).view('u1') for c in columns], 1)


def verify(path, table, layers):
    """Decodes every matrix with the engine and compares it with the source: table [dimensions, tokens], four matrices
    per layer."""
    from .core import last_error, library
    dll = library()
    h = dll.zd_open(str(path).encode(), 1, 0, 0)
    need(h, 'verification: ' + ('' if h else last_error()))

    def check(job):
        layer, i, w = job
        k, n = w.shape
        o = np.empty((n // 32, k // 4, 32, 4), 'i2')
        need(not dll.zd_unfold(h, layer, i, o.ctypes.data), 'verification')
        for p in range(n // 32):
            same = np.array_equal(o[p].transpose(0, 2, 1).reshape(k, 32), w[:, 32 * p:32 * p + 32])
            need(same, f'verification of layer {layer}, matrix {i}')

    try:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check, [(-1, 0, table)] + [(l, i, w) for l, x in enumerate(layers) for i, w in enumerate(x)]))
    finally:
        dll.zd_close(h)


# Compact files


def write_compact(path, m, positions=8192, small=True, text=None, note=None):
    """Writes a compact model. A matrix is (q, scale, bias): trellis integers [inputs, columns] with a scale and a bias
    per column. The token table is stored in the given order of tokens and has no bias. theta: base of the rotary
    embedding, 1e5 if it is missing. small: coded storage."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    q, scale, tokens = m['table']
    dim, vocab = q.shape
    matrices = [x for l in m['layers'] for x in l['m']]
    for w in [q] + [x[0] for x in matrices]:
        need(np.abs(w.astype('i4')).sum(0, dtype='i8').max() * 255 < 2**31, 'weights too large for 32-bit sums')
    wide = vocab > 65536  # the numbers of the tokens need more than 16 bits
    place = np.empty(vocab, '<u4')
    place[tokens] = np.arange(vocab)
    c, unit = halves(scale)
    numbers = [norms(q), c, tokens.astype('<u2')] + ([(tokens >> 16).astype('<u2')] if wide else [])
    trees, units = [(q, True, 0, side(*numbers))], [(unit, 1.)]
    for w, scale, bias in matrices:
        (c, u), (b, v) = halves(scale), halves(bias)
        trees.append((w, True, 0, side(c, b)))
        units.append((u, v))
    fronts = [np.concatenate([np.asarray(l[k], '<f2') for k in VECTORS]) for l in m['layers']]
    with File(temporary) as f:
        directories, codes, front = f.trees(trees, fronts, 'compact', small)
        at = [(d, *u) for d, u in zip(directories, units)]
        head = dict(table=at[0], codes=codes, place=f.put(place if wide else place.astype('<u2')),
                    norm=f.put(m['norm'].astype('f')), input=f.put(m['input'].astype('f')))
        layers = [dict(m=at[4 * i + 1:4 * i + 5], front=front[i], cache=f.put(l['cache'].astype('u1')))
                  for i, l in enumerate(m['layers'])]
        first = m['layers'][0]
        shape = dim, first['m'][3][0].shape[0], len(first['cache']), dim // 64, vocab, positions
        size = f.finish(1, small, shape, m.get('theta', 1e5), head, layers, text, note)
    verify(temporary, q, [[x[0] for x in l['m']] for l in m['layers']])
    os.replace(temporary, path)
    return size


def read_compact(path):
    """The arguments of write_compact from a compact file, number by number: model, positions, text, note."""
    from .core import Model
    raw = np.memmap(path, 'u1', 'r')
    h = struct.unpack(HEADER, raw[:struct.calcsize(HEADER)].tobytes())
    need(h[1:3] == (VERSION, 1), 'not a compact file of this version')
    small, count, dim, hidden, kv, heads, vocab, positions = h[3:11]
    table, unit = h[13:15]
    place, norm, inputs, cos, sin = h[17:22]
    layer, text, note = h[23:26]
    wide = vocab > 65536

    def get(at, n, kind):
        return np.frombuffer(raw[at:at + n * np.dtype(kind).itemsize].tobytes(), kind)

    def numbers(directory, columns, size):
        """What lies before the panels of a matrix, [panels, size/2]."""
        step = 8 if small else PANEL.itemsize
        at = raw[directory:directory + columns // 32 * step].reshape(-1, step)[:, :8].copy().view('<i8')[:, 0]
        return np.stack([get(a - size, size // 2, '<f2') for a in at])

    with Model(path, 1) as m:

        def integers(layer, i, k, n):
            x = np.empty((n // 32, k // 4, 32, 4), 'i2')
            need(not m.dll.zd_unfold(m.h, layer, i, x.ctypes.data), 'cannot read the weights')
            return x.transpose(1, 3, 0, 2).reshape(k, n)

        x = numbers(table, vocab, 256 if wide else 192)
        tokens = x[:, 64:].copy().view('<u2').astype('i8')
        tokens = (tokens[:, :32] + (tokens[:, 32:] << 16 if wide else 0)).reshape(-1)
        layers, size = [], struct.calcsize(LAYER)
        for l in range(count):
            y = struct.unpack(LAYER, raw[layer + l * size:layer + (l + 1) * size].tobytes())
            front, cache = y[12:14]
            matrices = []
            for i, (k, n) in enumerate(((dim, (heads + 2 * kv) * 64), (dim, dim), (dim, 2 * hidden), (hidden, dim))):
                at, scale, bias = y[3 * i:3 * i + 3]
                z = numbers(at, n, 128)
                matrices.append((integers(l, i, k, n), z[:, :32].reshape(-1).astype('d') * scale,
                                 z[:, 32:].reshape(-1).astype('d') * bias))
            v = get(front, 6 * dim + hidden, '<f2')
            vectors = {k: v[i * dim:(i + 1) * dim] if i < 6 else v[6 * dim:] for i, k in enumerate(VECTORS)}
            layers.append(dict(m=matrices, cache=get(cache, kv * 32, 'u1').reshape(kv, 2, 16), **vectors))
        turn = [get(at, 32 * (128 + (positions + 127) // 128), '<f4') for at in (cos, sin)]
        theta = base(np.arctan2(turn[1][32:64], turn[0][32:64]))  # of position 1
        table = rotary(128 * (positions + 127) // 128, theta)[:, np.r_[:128, :positions:128]]
        need(np.array_equal(table.reshape(2, -1), turn), 'unsupported rotary embedding')
        model = dict(table=(integers(-1, 0, dim, vocab), x[:, 32:64].reshape(-1).astype('d') * unit, tokens),
                     norm=get(norm, dim, '<f4'), input=get(inputs, dim, '<f4'), layers=layers, theta=theta)
        info = m.note()
    size = struct.unpack('<6i', raw[text:text + 24].tobytes())[5] if text else 0
    return model, positions, raw[text:text + size].tobytes() if text else None, info


# Exact files


def source(path):
    """Weights, scales, norms and the base of the rotary embedding of the export."""
    import onnx
    from onnx import numpy_helper
    graph = onnx.load(str(path)).graph
    items, nodes = {t.name: t for t in graph.initializer}, {n.name: n for n in graph.node}
    get = lambda name: numpy_helper.to_array(items[name])
    layers = sum(name.endswith('/self_attn/q_proj/MatMul_quant') for name in nodes)
    need(layers, 'not a supported INT8 export: no quantised q_proj products')

    def weight(layer, name):
        block = 'self_attn' if name[0] in 'qkvo' else 'mlp'
        _, w, _, zero, *_ = nodes[f'/model/layers.{layer}/{block}/{name}/MatMul_quant'].input
        scale = get(w.removesuffix('_quantized') + '_scale')
        w, zero = get(w), get(zero)
        need(w.dtype == np.int8 and zero.size == 1 and not zero.any() and scale.size == 1 and scale.dtype == np.float32,
             'weights must be symmetric INT8 with one scale per matrix')
        return w, scale.reshape(())[()]

    norm = lambda name: get(name + '.weight').astype('f')
    speed = '/model/rotary_emb/Expand'
    need(speed in nodes, 'not a supported INT8 export: no rotary embedding')
    table, scale, zero = (get('model.embed_tokens.weight_' + k) for k in ('quantized', 'scale', 'zero_point'))
    need(table.dtype == np.uint8 and scale.size == 1, 'the token table must be UINT8 with one scale')
    return dict(
        layers=[dict({k: weight(i, k) for k in NAMES}, n1=norm(f'model.layers.{i}.input_layernorm'),
                     n2=norm(f'model.layers.{i}.post_attention_layernorm')) for i in range(layers)],
        norm=norm('model.norm'), table=table, scale=scale.reshape(())[()], zero=int(zero.reshape(())),
        theta=base(get(nodes[speed].input[0]).ravel()))


def interleave(a, b):
    """16 columns of a, 16 of b, and so on."""
    k, n = a.shape
    return np.stack([a.reshape(k, n // 16, 16), b.reshape(k, n // 16, 16)], 2).reshape(k, 2 * n)


def write_exact(path, m, positions=8192, small=False, text=None, note=None):
    """m: see `source`. small: coded storage."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    vocab, dim = m['table'].shape
    q, k, gate = (m['layers'][0][name][0].shape[1] for name in ('q_proj', 'k_proj', 'gate_proj'))
    need(q == dim and q % 64 == 0, 'attention heads must have 64 dimensions')
    need(vocab % 32 == 0 and gate % 32 == 0, 'unsupported geometry')
    matrices = []
    for l in m['layers']:
        qkv = np.concatenate([l[name][0] for name in NAMES[:3]], 1)
        matrices.append((qkv, l['o_proj'][0], interleave(l['gate_proj'][0], l['up_proj'][0]), l['down_proj'][0]))
    centred = m['table'].T.astype('i2') - np.int16(m['zero'])
    trees = [(centred, False, m['zero'] - 128, side(norms(centred)))] + [(w, False) for l in matrices for w in l]
    with File(temporary) as f:
        fronts = [np.concatenate([l['n1'], l['n2']]) for l in m['layers']]
        directories, codes, front = f.trees(trees, fronts, 'exact', small)
        at = [(d, 1., 1.) for d in directories]
        head = dict(table=at[0], codes=codes, norm=f.put(m['norm']), scale=m['scale'], zero=m['zero'])
        layers = [dict(m=at[4 * i + 1:4 * i + 5], front=front[i], scales=[l[name][1] for name in NAMES])
                  for i, l in enumerate(m['layers'])]
        shape = dim, gate, k // 64, q // 64, vocab, positions
        size = f.finish(0, small, shape, m.get('theta', 1e5), head, layers, text, note)
    verify(temporary, m['table'].T.astype('i2') - 128, matrices)
    os.replace(temporary, path)
    return size


def convert(path, out, positions=8192, small=False, text=None, note=None):
    """An exact file from an INT8 export. text: see text.py. note: what `info` shows, for example the licence of the
    model."""
    path = Path(path)
    m = source(path)
    size = m['table'].nbytes + sum(l[name][0].nbytes for l in m['layers'] for name in NAMES)
    note = dict(kind='exact', source=path.name, source_sha256=digest(path), int8_bytes=size) | (note or {})
    written = write_exact(out, m, positions, small, text, note)
    return dict(note, bytes=written, ratio=round(written / size, 4))
