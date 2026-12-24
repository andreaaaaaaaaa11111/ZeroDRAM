"""Files of large models (kind 2, format 7). Their weights are in blocks of whole numbers with a step of their own
(src/grid.hpp), attention heads have 64 or 128 dimensions with normalised queries and keys, and a layer can have many
experts, which stay in the file until a token needs them. DeepSeek V4 has other layers (kind 3, format 8). See
docs/format.md."""
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .convert import FIRST, HEADER, LAYER, MAGIC, File, halves, lift, need, norms, seal, side
from .core import Error, last_error, library

VERSION = 7
DEEP = 8
MORE = '4q' + 'q2f' + '2q' + 'fi'  # what the header has after that of format 5
DEEP_MORE = '<2q4f2q4i2f4i'  # and what it has in files of kind 3
DEEP_LAYER = '<' + 'q2f' * 12 + '3q2i'
PAGE = 16384  # experts start at multiples of this
VECTORS = 'n1', 'z1', 'n2', 'z2', 'ao', 'zo', 'zd', 'nq', 'nk'  # of a layer, in the order of the file


def checksum(b):
    """CRC-32C."""
    b = np.frombuffer(b, 'u1') if isinstance(b, bytes) else np.ascontiguousarray(b).view('u1')
    return library().zd_checksum(b.ctypes.data, b.size)


def blocks(w, kind, numbers, start=0):
    """Packs a matrix [inputs, columns] of numbers t*(2y+1), 0 in blocks of zeros. kind [inputs/4, columns/32]: the
    bits of y, plus 16 if t is 3. numbers [panels, bytes]: what lies before every panel. start: where the bytes will
    be. Returns them, and the places of the panels in units of 16 bytes."""
    w, kind, numbers = (np.ascontiguousarray(a, t) for a, t in ((w, '<i2'), (kind, 'u1'), (numbers, 'u1')))
    k, n = w.shape
    need(kind.shape == (k // 4, n // 32) and len(numbers) == n // 32, 'wrong shape')
    lead = numbers.shape[1]
    out = np.empty(int((kind > 0).sum()) * 192 + n // 32 * (lead + 64 * (k // 1024 + 1)), 'u1')
    at = np.empty(n // 32, '<u4')
    size = library().zd_blocks(w.ctypes.data, kind.ctypes.data, k, n, numbers.ctypes.data, lead, start, out.ctypes.data,
                               at.ctypes.data)
    need(size >= 0, 'weights out of range')
    return out[:size], at


def larger(up, vectors, *matrices):
    """Vectors times a power of two, and the matrices whose inputs are made with them, with smaller columns."""
    return [np.asarray(v, 'd') * up for v in vectors], [(w, k, np.asarray(c, 'd') / up, b) for w, k, c, b in matrices]


def gated(up, matrix):
    """The matrix of the hidden units, when what the gates multiply is larger by this factor."""
    w, kind, scale, bias = matrix
    f = np.where(np.arange(len(scale)) & 16, up, 1.)
    return w, kind, np.asarray(scale, 'd') * f, np.asarray(bias, 'd') * f


def wide(l):
    """A layer whose vectors use the whole range of half precision. more: how much larger the input of its experts is."""
    l, m = dict(l), list(l['m'])
    if 'half' in l:  # kind 3
        half = l['half'] = list(l['half'])
        for i, to in (2, [0]), (4, [11]), (6, [1]), (8, range(2, 10)):
            l['more'] = lift(*half[i:i + 2]) if i == 4 else l.get('more')
            half[i:i + 2], new = larger(lift(*half[i:i + 2]), half[i:i + 2], *(m[j] for j in to))
            for j, x in zip(to, new):
                m[j] = x
        return l | dict(m=m)
    for names, i in (('n1', 'z1'), 0), (('ao', 'zo'), 1), (('n2', 'z2'), 2), (('zd',), 3):
        if names[0] in l:
            up = lift(*(l[k] for k in names))
            vectors, (m[i],) = larger(up, [l[k] for k in names], m[i])
            l.update(zip(names, vectors))
            if i == 2:
                l['more'] = up
            if i == 3:
                m[2] = gated(up, m[2])
    # what the queries are multiplied with and what the keys are multiplied with, equally far from the ends
    q, k = (float(np.median(np.abs(l[k]))) for k in ('nq', 'nk'))
    up = 2.**np.rint(np.log2(k / q) / 2) if k and q else 1.
    return l | dict(m=m, nq=np.asarray(l['nq'], 'd') * up, nk=np.asarray(l['nk'], 'd') / up)


def expert(gate, down, mean):
    """The bytes of an expert. gate, down: (numbers, kind, scale, bias) as for `blocks`, with a scale and a bias per
    column. The columns of gate: 16 for gates, 16 for what they multiply, and so on. mean: is subtracted from the hidden
    units. In files of kind 3 the factors of the hidden units follow."""
    up, units, parts, places = lift(mean), [], [], []
    if len(mean) < gate[0].shape[1]:
        gate = gated(up, gate)
    (mean,), (down,) = larger(up, [mean], down)
    at = top = (16 + 2 * len(mean) + 4 * ((gate[0].shape[1] + down[0].shape[1]) // 32) + 15) // 16 * 16
    for w, kind, scale, bias in (gate, down):
        (c, u), (b, v) = halves(scale), halves(bias)
        units.append((u, v))
        data, place = blocks(w, kind, side(c, b), at)
        parts.append(data)
        places.append(place)
        at += len(data)
    head = struct.pack('<4f', units[0][0], units[1][0], units[0][1], units[1][1]) + \
        np.asarray(mean, '<f2').tobytes() + b''.join(p.tobytes() for p in places)
    return b''.join([head.ljust(top, b'\0'), *(p.tobytes() for p in parts)])


def speeds(theta, dimensions, stretch=None):
    """How far a position turns every pair of dimensions of the queries and keys. stretch: factor, length, fast, slow as
    in YaRN. Pairs that turn less than `slow` times in a text of this length then turn slower by the factor, those with
    more than `fast` turns stay as they are."""
    v = float(theta)**(-np.arange(0, dimensions, 2) / dimensions)
    if stretch is None:
        return v
    factor, length, fast, slow = stretch
    low, high = (dimensions * np.log(length / (x * 2 * np.pi)) / (2 * np.log(theta)) for x in (fast, slow))
    low, high = max(np.floor(low), 0), min(np.ceil(high), dimensions - 1)
    part = np.clip((np.arange(dimensions // 2) - low) / max(high - low, .001), 0, 1)
    return v * (1 - part) + v / factor * part


def rotary(positions, speed):
    """Cosine and sine [2, positions, dimensions/2]."""
    angle = np.arange(positions)[:, None] * speed
    return np.stack([np.cos(angle), np.sin(angle)]).astype('<f4')


def frequency(share):
    """Shares of all tokens as the file holds them: 16383 for all, 1024 less for half of them, and so on."""
    return np.clip(np.rint(16383 + 1024 * np.log2(np.maximum(share, 1e-9))), 1, 16383).astype('<i8')


def names(tokens, scale, norm=None):
    """What lies before the panels of a token table, and the unit of the scales."""
    c, unit = halves(scale)
    norm = np.zeros(len(c), '<f2') if norm is None else norm
    return side(norm, c, tokens.astype('<u2'), (tokens >> 16).astype('<u2')), unit


def write_large(path, m, experts=(), positions=32768, text=None, note=None, jobs=4):
    """Writes the file of a large model.

    m: kv, heads, head (dimensions of a head), hidden, eps, top (experts per token, 0 for ordinary layers) and share:
    an expert with a smaller share in the result for a token is left out (0: none). often [layers, experts], if it is
    known: the share of the tokens that use an expert, in many kinds of texts.
    speed: see `speeds`.
    norm: vector of the last normalisation. input: vector of the token table.
    table: (numbers, kind, scale, tokens) for `blocks`, with the columns in the order of `tokens`.
    first: the same for the input, or None if both are the same table.
    layers: dicts with m, the matrices (numbers, kind, scale, bias), VECTORS (nq and nk [kv heads, head], zd only in
    ordinary layers) and cache [kv heads, streams, 16].
    deep: files of kind 3 (kv is 1, head 512, and the last expert of every layer is the shared one). query, rank, choice,
    limit, scale: see DeepFile in src/model.hpp. mixer: the last mixing [4 dim, 4] and its base. speed: of layers with older
    vectors. Then the layers have 12 matrices, half and full (the vectors that the file holds with 16 and 32 bits, in the
    order of zd_model::open), ratio, and hash [tokens, top] or None.
    experts: results of `expert` for all experts of the first layer, then those of the next one."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    w, kind, scale, tokens = m['table']
    dim, vocab = w.shape
    layers, large, deep = [wide(l) for l in m['layers']], vocab > 65536, m.get('deep')
    need(vocab % 32 == 0 and dim % 32 == 0, 'unsupported geometry')

    def places(tokens):
        a = np.empty(vocab, '<u4')
        a[tokens] = np.arange(vocab)
        return a if large else a.astype('<u2')

    def packed(matrix):
        w, kind, scale, bias = matrix
        (c, u), (b, v) = halves(scale), halves(bias)
        return *blocks(w, kind, side(c, b)), u, v

    with File(temporary) as f, ThreadPoolExecutor(jobs) as pool:
        long = 2.**max(0, np.ceil(np.log2(np.sqrt((w.astype('i8')**2).sum(0).max() + 1)) - 15.9))
        numbers, unit = names(tokens, scale, norms(w, long))
        data, at = blocks(w, kind, numbers if large else numbers[:, :192])
        table = at + f.put(data, 16) // 16, unit, long
        records, directories = [], []
        for l, parts in zip(layers, pool.map(lambda l: [packed(x) for x in l['m']], layers)):
            front = 0 if deep else f.put(np.concatenate([np.asarray(l[k], '<f2').ravel() for k in VECTORS if k in l]))
            directories.append([(at + f.put(data, 16) // 16, u, v) for data, at, u, v in parts])
            records.append(front)
        f.at = f.small = (f.at + 63) // 64 * 64
        head = dict(table=(f.put(table[0].view('u1')), *table[1:]), place=f.put(places(tokens)),
                    norm=f.put(m['norm'].astype('<f4')), input=f.put(m['input'].astype('<f4')))
        # the turn of a position is the sum of two turns
        turns = lambda speed: rotary(128 * ((positions + 127) // 128), speed)[:, np.r_[:128, :positions:128]]
        t = turns(m['speed'])
        head.update(cos=f.put(t[0]), sin=f.put(t[1]))
        flat = lambda x, kind: np.concatenate([np.asarray(v, kind).ravel() for v in x])
        if deep:
            t, (mixer, base) = turns(deep['speed']), deep['mixer']
            last = f.put(np.asarray(mixer, '<f2')), *map(float, base), f.put(t[0]), f.put(t[1])
        b = b''
        for l, front, parts in zip(layers, records, directories):
            matrices = [(f.put(at.view('u1')), u, v) for at, u, v in parts] + [(0, 1., 1.)] * (4 - len(parts))
            if deep:
                b += struct.pack(DEEP_LAYER, *(x for y in matrices for x in y), f.put(flat(l['half'], '<f2')),
                                 f.put(flat(l['full'], '<f4')),
                                 0 if l['hash'] is None else f.put(np.ascontiguousarray(l['hash'], 'u1')), l['ratio'], 0)
                continue
            cache = f.put(l['cache'].astype('u1'))
            b += struct.pack(LAYER, *(x for y in matrices for x in y), front, cache, *[1.] * 7, 0)
        head['layer'] = f.put(b)
        if deep:
            tail = struct.pack(DEEP_MORE, head.pop('layer'), *last, deep['query'], 8, deep['rank'], deep['choice'],
                               deep['limit'], deep['scale'], *[0] * 4)
        if text:
            head['text'] = f.put(text)
        if note:
            b = json.dumps(note, ensure_ascii=False).encode()
            head['note'] = f.put(struct.pack('<I', len(b)) + b)
        # The places of what comes later get their room now.
        first, seat, directory, count = (0, 1., 1.), 0, 0, 0
        if m.get('first'):
            w, kind, scale, order = m['first']
            seat = f.put(places(order))
            first = f.put(np.zeros(vocab // 32, '<u4').view('u1'))
        if m['top']:
            experts = iter(experts)
            count = m['count']
            number = len(layers) * (count + bool(deep))
            directory = f.put(np.zeros((number, 2), '<i8'))
        far = (f.at + 1024 + FIRST - 1) // FIRST * FIRST  # reads can go beyond the last item
        f.f.truncate(far)
        f.at = far
        if m.get('first'):
            numbers, unit = names(order, scale)
            data, at = blocks(w, kind, numbers)
            end = f.at + len(data)
            end = (end + PAGE - 1) // PAGE * PAGE if m['top'] else (end + 1024 + FIRST - 1) // FIRST * FIRST
            data = np.concatenate([data, np.zeros(end - f.at - len(data), 'u1')])
            starts = at.astype('i8') * 16 - 256
            for a, e in zip(starts, np.append(starts[1:], len(data))):  # every part is checked when it is read
                data[a:a + 4] = np.frombuffer(struct.pack('<I', checksum(data[a + 64:e])), 'u1')
            f.f.seek(first)
            f.f.write((at + far // 16).astype('<u4').tobytes())
            first = first, unit, 1.
            f.at = f.put(data, 1) + len(data)
        if m['top']:
            entries = np.zeros(number, [('at', '<i8'), ('bytes', '<u4'), ('check', '<u4')])
            for i in range(len(entries)):
                b = np.frombuffer(next(experts), 'u1').copy()
                b[:4].view('<f4')[:] /= layers[i // (count + bool(deep))]['more']  # the unit of its first matrix
                entries[i] = f.put(b, PAGE), len(b), checksum(b)
            need(next(experts, None) is None, 'too many experts')
            if m.get('often') is not None:
                entries['at'] += frequency(m['often']).ravel()
            f.f.seek(directory)
            f.f.write(entries.tobytes())
        size = max(far, (f.at + 1024 + PAGE - 1) // PAGE * PAGE if m['top'] else f.at)
        f.f.truncate(size)
        items = 'codes', 'place', 'norm', 'input', 'cos', 'sin', 'turn', 'layer', 'text', 'note'
        f.f.seek(0)
        f.f.write(struct.pack(HEADER, MAGIC, DEEP if deep else VERSION, 3 if deep else 2, 0, len(layers), dim, m['hidden'], m['kv'], m['heads'], vocab,
                              positions, size, f.small, *head['table'], *(head.get(k, 0) for k in items), 1., m['eps'], 0,
                              0, bytes(32)) + struct.pack('<' + MORE, m['head'], count, m['top'], far, *first, seat,
                                                          directory, m.get('share', 0), 0)
                  + (tail if deep else b''))
        f.f.flush()
        seal(temporary, far, checksum)
    verify(temporary, m)
    os.replace(temporary, path)
    return size


def verify(path, m):
    """Opens a file, which checks all numbers, and compares its matrices, except those of the experts, with the source.
    The packer has read back every matrix already."""
    dll = library()
    h = dll.zd_open(str(path).encode(), 0, 0, 0)
    if not h:
        raise Error('verification: ' + last_error())
    try:
        jobs = [(-1, 0, m['table'][0])] + ([(-1, 1, m['first'][0])] if m.get('first') else [])
        for layer, i, w in jobs + [(l, i, x[0]) for l, y in enumerate(m['layers']) for i, x in enumerate(y['m'])]:
            k, n = w.shape
            o = np.empty((n // 32, k // 4, 32, 4), 'i2')
            need(not dll.zd_unfold(h, layer, i, o.ctypes.data), 'verification')
            for p in range(n // 32):
                same = np.array_equal(o[p].transpose(0, 2, 1).reshape(k, 32), w[:, 32 * p:32 * p + 32])
                need(same, f'verification of layer {layer}, matrix {i}')
    finally:
        dll.zd_close(h)
