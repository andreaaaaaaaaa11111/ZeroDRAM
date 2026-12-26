"""Files of large models (kind 2, format 7 or 10). Their weights are in blocks of whole numbers with a step of their own
(src/grid.hpp), attention heads have 64 or 128 dimensions with normalised queries and keys, and a layer can have many
experts, which stay in the file until a token needs them. DeepSeek V4 (kind 3, format 8) and hybrid models such as
Qwen4-35B-A3B (kind 4, format 9) have other layers. See docs/format.md."""
import fcntl
import json
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .convert import FIRST, HEADER, LAYER, MAGIC, File, halves, lift, need, norms, seal, side, squares
from .core import Error, last_error, library

VERSION = {2: 7, 3: 8, 4: 9}
RAW, BOUNDED, FOURS, SINKS = 1, 2, 4, 8  # how layers can differ from the others of kind 2, format 10: see Ways in src/model.hpp
STEEP, BOUND = 1.702, 7  # BOUNDED: units are g*sigmoid(STEEP*g)*(u+1) with g up to BOUND and u between -BOUND and BOUND
MORE = '4q' + 'q2f' + '2q' + 'fI'  # what the header has after that of format 5
DEEP_MORE = '<2q4f2q4i2f4i'  # and what it has in files of kind 3
DEEP_LAYER = '<' + 'q2f' * 12 + '3q2i'
HYBRID_MORE = '<q2Q12i', '<6q' + 'q2f' * 2 + 'q'  # the same for files of kind 4, with the place of the n-grams between them
HYBRID_LAYER = '<' + 'q2f' * 8 + 'q'
PAGE = 16384  # experts start at multiples of this
SHEET = 4096  # bytes of a page with rows of n-grams
VECTORS = 'n1', 'z1', 'n2', 'z2', 'ao', 'zo', 'zd', 'nq', 'nk', 'sink'  # of a layer, in the order of the file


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


def fours(code, power, numbers, start=0):
    """Packs a matrix whose weights have 4 bits, as they are (src/fours.hpp). code [columns, inputs]: 0 to 7 for 0 1 2 3 4 6
    8 12, and 8 more for those below zero. power [columns, inputs/32]: the power of two that 32 inputs of a column share, 0 to
    10. The rest is as for `blocks`."""
    code, power = np.asarray(code, 'u1'), np.asarray(power, 'u1')
    n, k = code.shape
    need(n % 32 == 0 and k % 32 == 0 and power.shape == (n, k // 32) and len(numbers) == n // 32, 'wrong shape')
    need(power.max() <= 10 and (2 ** power.astype('i4')).sum(1).max() <= 21900, 'weights out of range')
    c = code.reshape(n // 32, 4, 2, 4, k // 32, 8, 4).transpose(0, 4, 5, 1, 2, 3, 6)  # panel, section, block, pair, half
    c = (c[:, :, :, :, 0] | c[:, :, :, :, 1] << 4).reshape(n // 32, k // 32, 512)
    p = power.reshape(n // 32, 4, 2, 4, k // 32).transpose(0, 4, 2, 1, 3)
    p = (p[:, :, 0] | p[:, :, 1] << 4).reshape(n // 32, k // 32, 16)
    out = np.concatenate([numbers, np.concatenate([p, c], 2).reshape(n // 32, -1)], 1)
    return out.ravel(), ((start + numbers.shape[1] + np.arange(n // 32) * out.shape[1]) // 16).astype('<u4')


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
    if 'half' in l:  # kinds 3 and 4: pairs of vectors, and the matrices whose inputs are made with them
        half = l['half'] = list(l['half'])
        for i, to in (((0, [1]), (2, [3]), (4, [5]), (6, [7]), (8, [4])) if 'looks' in l else
                      ((2, [0]), (4, [11]), (6, [1]), (8, range(2, 10)))):
            if to[0] in (7, 11):  # the router. The experts have the same input
                l['more'] = lift(*half[i:i + 2])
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
    if 'nq' not in l:
        return l | dict(m=m)
    # what the queries are multiplied with and what the keys are multiplied with, equally far from the ends
    q, k = (float(np.median(np.abs(l[k]))) for k in ('nq', 'nk'))
    up = 2.**np.rint(np.log2(k / q) / 2) if k and q else 1.
    return l | dict(m=m, nq=np.asarray(l['nq'], 'd') * up, nk=np.asarray(l['nk'], 'd') / up)


def expert(gate, down, mean):
    """The bytes of an expert. gate, down: (numbers, kind, scale, bias) as for `blocks`, with a scale and a bias per
    column. If kind is a pair it has the code and the power for `fours`, and the numbers are not needed. With BOUNDED the mean
    must be 0. The columns of gate: 16 for gates, 16 for what they multiply, and so on. mean: is subtracted from the hidden
    units. In files of kind 3 the factors of the hidden units follow."""
    up, units, parts, places = lift(mean), [], [], []
    if len(mean) < len(gate[2]):
        gate = gated(up, gate)
    (mean,), (down,) = larger(up, [mean], down)
    at = top = (16 + 2 * len(mean) + 4 * ((len(gate[2]) + len(down[2])) // 32) + 15) // 16 * 16
    for w, kind, scale, bias in (gate, down):
        (c, u), (b, v) = halves(scale), halves(bias)
        units.append((u, v))
        data, place = fours(*kind, side(c, b), at) if isinstance(kind, tuple) else blocks(w, kind, side(c, b), at)
        parts.append(data)
        places.append(place)
        at += len(data)
    head = struct.pack('<4f', units[0][0], units[1][0], units[0][1], units[1][1]) + \
        np.asarray(mean, '<f2').tobytes() + b''.join(p.tobytes() for p in places)
    return b''.join([head.ljust(top, b'\0'), *(p.tobytes() for p in parts)])


def speeds(theta, dimensions, stretch=None, whole=True):
    """How far a position turns every pair of dimensions of the queries and keys. stretch: factor, length, fast, slow as
    in YaRN. Pairs that turn less than `slow` times in a text of this length then turn slower by the factor, those with
    more than `fast` turns stay as they are. whole: these limits are at whole dimensions."""
    v = float(theta)**(-np.arange(0, dimensions, 2) / dimensions)
    if stretch is None:
        return v
    factor, length, fast, slow = stretch
    low, high = (dimensions * np.log(length / (x * 2 * np.pi)) / (2 * np.log(theta)) for x in (fast, slow))
    low, high = (np.floor(low), np.ceil(high)) if whole else (low, high)
    low, high = max(low, 0), min(high, dimensions - 1)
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


def sheets(rows, total, size):
    """Pages with the rows of n-grams, `size` bytes each. rows(a, b): those from a to b-1."""
    fit = (SHEET - 4) // size
    for a in range(0, total, step := 1024 * fit):
        r = np.ascontiguousarray(rows(a, min(total, a + step)))
        need(r.dtype == np.uint8 and r.shape == (min(total, a + step) - a, size), 'wrong rows of n-grams')
        out = np.zeros((-(-len(r) // fit), SHEET), 'u1')
        out[:len(r) // fit, :fit * size] = r[:len(r) // fit * fit].reshape(-1, fit * size)
        left = r[len(r) // fit * fit:].ravel()
        out[-1, :len(left)] = left if len(left) else out[-1, :0]
        for p in out:
            p[-4:] = np.frombuffer(struct.pack('<I', checksum(p[:-4])), 'u1')
        yield out


def write_large(path, m, experts=(), positions=32768, text=None, note=None, jobs=4):
    """Writes the file of a large model.

    m: kv, heads, head (dimensions of a head), hidden, eps, top (experts per token, 0 for ordinary layers) and share:
    an expert with a smaller share in the result for a token is left out (0: none). often [layers, experts], if it is
    known: the share of the tokens that use an expert, in many kinds of texts. ways, window: see Ways in src/model.hpp and
    Header. With RAW the layers have no nq and nk, with SINKS they have sink [heads].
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
    hybrid: files of kind 4 (norm is what the numbers of the branches are multiplied with in the last sum, and the last
    expert of every layer is the shared one). rank, keys, twins, asks, reach: see HybridFile. last: the two matrices of the
    last gate and its vectors n and z. grams: None or place, count, step, window, stop, factor, prime [grams], begin [grams],
    book [2^window, count] and rows(a, b), the bytes of these rows. The layers have looks, 8 matrices (None: there is none)
    and half, all vectors in the order of zd_model::open.
    experts: results of `expert` for all experts of the first layer, then those of the next one."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    w, kind, scale, tokens = m['table']
    dim, vocab = w.shape
    layers, large, deep, hybrid = [wide(l) for l in m['layers']], vocab > 65536, m.get('deep'), m.get('hybrid')
    kind4, own = 4 if hybrid else 3 if deep else 2, bool(deep or hybrid)  # own: layers with one more expert
    ways = m.get('ways', 0) | m.get('window', 0) << 16
    if hybrid:
        up = lift(*hybrid['last'][2:])
        close, (down,) = larger(up, hybrid['last'][2:], hybrid['last'][0])
        layers.append(dict(m=[down, hybrid['last'][1]]))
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
        long = 2.**max(0, np.ceil(np.log2(np.sqrt(squares(w).max() + 1)) - 15.9))
        numbers, unit = names(tokens, scale, norms(w, long))
        data, at = blocks(w, kind, numbers if large else numbers[:, :192])
        table = at + f.put(data, 16) // 16, unit, long
        records, directories = [], []
        for l, parts in zip(layers, pool.map(lambda l: [x and packed(x) for x in l['m']], layers)):
            front = 0 if own else f.put(np.concatenate([np.asarray(l[k], '<f2').ravel() for k in VECTORS if k in l]))
            directories.append([(x[1] + f.put(x[0], 16) // 16, *x[2:]) if x else None for x in parts])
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
            matrices = [(f.put(x[0].view('u1')), *x[1:]) if x else (0, 1., 1.) for x in parts]
            matrices += [(0, 1., 1.)] * (4 - len(parts))
            if hybrid:
                if 'looks' in l:
                    b += struct.pack(HYBRID_LAYER, *(x for y in matrices for x in y), f.put(flat(l['half'], '<f2')))
                else:
                    close = *matrices[0], *matrices[1], f.put(flat(close, '<f2'))
                continue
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
        if hybrid:
            g, mask = hybrid['grams'], sum(int(l.get('looks', 0)) << i for i, l in enumerate(layers))
            shape = [0] * 7
            where = [0] * 6
            if g:
                size = m['layers'][g['place']]['m'][0][0].shape[0] // len(g['prime'])  # numbers of a row
                shape = len(g['prime']), g['place'], size, g['step'], g['count'], g['window'], 0
                where = (f.put(np.asarray(g['book'], '<f4')), f.put(np.stack([g['prime'], g['begin']], 1).astype('<i8')),
                         g['stop'], *g['factor'])
            tail = (struct.pack(HYBRID_MORE[0], head.pop('layer'), mask & (1 << 64) - 1, mask >> 64,
                                *(hybrid[k] for k in ('rank', 'keys', 'twins', 'asks', 'reach')), *shape),
                    struct.pack(HYBRID_MORE[1], *where, *close))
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
            number = len(m['layers']) * (count + own)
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
                b[:4].view('<f4')[:] /= layers[i // (count + own)]['more']  # the unit of its first matrix
                entries[i] = f.put(b, PAGE), len(b), checksum(b)
            need(next(experts, None) is None, 'too many experts')
            if m.get('often') is not None:
                entries['at'] += frequency(m['often']).ravel()
            f.f.seek(directory)
            f.f.write(entries.tobytes())
        if hybrid:
            start = f.at = (f.at + PAGE - 1) // PAGE * PAGE
            for x in sheets(g['rows'], int(max(np.add(g['prime'], g['begin']))), size // g['count'] * g['step'] // 8) if g else ():
                f.put(x, SHEET)
            tail = tail[0] + struct.pack('<q', start if g else 0) + tail[1]
        size = max(far, (f.at + 1024 + PAGE - 1) // PAGE * PAGE if m['top'] else f.at)
        f.f.truncate(size)
        items = 'codes', 'place', 'norm', 'input', 'cos', 'sin', 'turn', 'layer', 'text', 'note'
        f.f.seek(0)
        f.f.write(struct.pack(HEADER, MAGIC, 10 if ways else VERSION[kind4], kind4, 0, len(m['layers']), dim, m['hidden'], m['kv'], m['heads'], vocab,
                              positions, size, f.small, *head['table'], *(head.get(k, 0) for k in items), 1., m['eps'], 0,
                              0, bytes(32)) + struct.pack('<' + MORE, m['head'], count, m['top'], far, *first, seat,
                                                          directory, m.get('share', 0), ways)
                  + (tail if own else b''))
        f.f.flush()
        seal(temporary, far, checksum)
    verify(temporary, m)
    os.replace(temporary, path)
    return size


class Journal:
    """Keeps a conversion inside the same file safe: how far it is, the new places of the experts, and an expert that must be
    written over itself. There are two copies of the state, so that one of them is always good."""
    TOP = '<8s4q'
    KEPT = '<4q16s2I'

    def __init__(self, path, size, count):
        self.path, self.size, self.turn, self.state = path, size, 0, None
        n = struct.calcsize(self.TOP) + 16 * count
        self.room = (n + 4 + PAGE - 1) // PAGE * PAGE
        self.f = open(path, 'r+b' if os.path.exists(path) else 'w+b')
        for slot in 0, 1:
            self.f.seek(slot * self.room)
            b = self.f.read(self.room)
            if len(b) < self.room:
                continue
            magic, turn, size, done, at = struct.unpack_from(self.TOP, b)
            if magic == b'ZDREPACK' and turn > self.turn and struct.unpack_from('<I', b, n)[0] == checksum(b[:n]):
                self.turn, self.state = turn, (size, done, at, np.frombuffer(b[n - 16 * count:n], '<i8').copy())

    def belongs(self, file, size, order, old):
        """Whether the state is about this file as it is now, and not about one that was here before."""
        if self.state[0] != size:
            return False
        new = self.state[3].view(old.dtype)
        for i in order[[0, self.state[1] - 1]] if 0 < self.state[1] <= len(order) else order[[0, -1]] if self.state[1] else ():
            b = os.pread(file, int(new['bytes'][i]), int(new['at'][i]) & (1 << 43) - PAGE)
            if len(b) != new['bytes'][i] or checksum(b) != new['check'][i]:
                return False
        return True

    def save(self, done, at, entries):
        self.turn += 1
        b = struct.pack(self.TOP, b'ZDREPACK', self.turn, self.size, done, at) + entries.tobytes()
        self.f.seek(self.turn % 2 * self.room)
        self.f.write((b + struct.pack('<I', checksum(b))).ljust(self.room, b'\0'))
        settle(self.f)

    def keep(self, done, at, entry, b):
        top = struct.pack(self.KEPT[:-2], self.size, done, at, len(b), entry.tobytes())
        self.f.seek(2 * self.room)
        self.f.write(top + struct.pack('<2I', checksum(b), checksum(top)) + b.tobytes())
        settle(self.f)

    def kept(self, done, at):
        self.f.seek(2 * self.room)
        top = self.f.read(struct.calcsize(self.KEPT))
        if len(top) < struct.calcsize(self.KEPT):
            return None
        *where, n, entry, check, own = struct.unpack(self.KEPT, top)
        if own != checksum(top[:-8]) or where != [self.size, done, at]:
            return None
        b = self.f.read(n)
        return (b, entry) if len(b) == n and checksum(b) == check else None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.f.close()


def settle(f):
    """What was written is on the disk now, even if the power fails."""
    f.flush()
    if sys.platform == 'darwin':
        fcntl.fcntl(f.fileno(), fcntl.F_FULLFSYNC)
    else:
        os.fsync(f.fileno())


def repack(source, target, packed=True, jobs=4):
    """Writes the same model with packed experts (storage 1), or with experts as they are in memory. No weight changes: every
    expert is unpacked again and compared. target may be the source itself, if there is no room for a second file, but only for
    packing. If that is interrupted, the file is of no use until the same call has finished the work: FILE.repack knows how far
    it was. Returns the size."""
    dll, same = library(), os.path.exists(target) and os.path.samefile(source, target)
    need(packed or not same, 'experts that get larger need another file')
    temporary, notes = Path(target) if same else Path(target).with_suffix('.tmp'), f'{target}.repack'
    a = os.open(source, os.O_RDONLY)
    top = bytearray(os.pread(a, FIRST, 0))
    h, more = struct.unpack_from(HEADER, top), struct.unpack_from('<' + MORE, top, struct.calcsize(HEADER))
    kind, storage, layers, dim, hidden, size = *h[2:7], h[11]
    count, far, directory = layers * (more[1] + (kind > 2)), more[3], more[8]
    need(h[0] == MAGIC and kind > 1 and count, 'this is not a model with experts')
    need(h[1] != 10 or not more[-1] & FOURS, 'the experts of this model are as small as they get')
    old = np.frombuffer(os.pread(a, 16 * count, directory), [('at', '<i8'), ('bytes', '<u4'), ('check', '<u4')])
    if same and storage and os.path.exists(notes):  # perhaps only the last step is missing
        with Journal(notes, size, count) as journal:
            last = journal.state
        if last and np.array_equal(last[3].view(old.dtype), old):
            os.close(a)
            finish(target, far)
            os.remove(notes)
            return size
    need(storage == (not packed), 'the file has this storage already')
    journal = Journal(notes, size, count) if same else None
    new, place = old.copy(), old['at'] & (1 << 43) - PAGE
    order = np.argsort(place, kind='stable')

    def change(b, pack):
        out = np.empty(len(b) * 4 + (1 << 20), 'u1')
        n = dll.zd_tight(dim, hidden, kind == 3, pack, b.ctypes.data, len(b), out.ctypes.data, len(out))
        need(n > 0, 'an expert is damaged')
        return out[:n].copy()

    def job(i):
        b = np.frombuffer(os.pread(a, int(old['bytes'][i]), int(place[i])), 'u1')
        need(checksum(b) == old['check'][i], 'an expert is damaged')
        c = change(b, packed)
        need(np.array_equal(change(c, not packed), b), 'an expert does not come back')
        if not packed:
            return c, 0
        n = c[8:12].view('<u4')[0]  # parts of each sort. The last bits begin where the last part of the first sort ends
        share = min(255, -(-256 * int(c[20 + 8 * (n - 1):][:4].view('<u4')[0]) // len(c)))
        return c, share << 56 | -(-len(b) // PAGE) << 43

    done, at = 0, int(place[order[0]])
    with open(temporary, 'r+b' if same else 'w+b') as f, ThreadPoolExecutor(jobs) as pool, journal or nullcontext():

        def write(b, to):
            f.seek(to)
            f.write(b)

        for x in range(0, 0 if same else at, 1 << 24):
            f.write(os.pread(a, min(1 << 24, at - x), x))
        if same and journal.state and journal.belongs(a, size, order, new):
            _, done, at, entries = journal.state
            new = entries.view(new.dtype).copy()
            if last := journal.kept(done, at):  # its old place is perhaps gone
                gap = -at % PAGE
                write(bytes(gap) + last[0], at)
                settle(f)
                new[order[done]] = np.frombuffer(last[1], new.dtype)[0]
                done, at = done + 1, at + gap + len(last[0])
        free = 0  # what lies before this is not needed any more, even if the power fails now

        def clear(done, at, up):  # the same for everything before `up`
            nonlocal free
            settle(f)
            journal.save(done, at, new)
            free = up

        waiting = [pool.submit(job, i) for i in order[done:done + 4 * jobs]]
        for n in range(done, count):
            i = order[n]
            b, extra = waiting.pop(0).result()
            waiting += [pool.submit(job, k) for k in order[n + 4 * jobs:n + 4 * jobs + 1]]
            gap = -at % PAGE
            entry = np.array([(0, len(b), checksum(b))], new.dtype)
            entry['at'] = np.array(at + gap | int(old['at'][i]) & PAGE - 1 | extra, '<u8').view('<i8')
            end = at + gap + len(b)
            if same and end > free:
                clear(n, at, int(place[i]))
                if end > free:
                    need(end <= (int(place[order[n + 1]]) if n + 1 < count else size), 'the experts do not get smaller')
                    journal.keep(n, at, entry, b)
            write(bytes(gap) + b.tobytes(), at)
            new[i], at = entry[0], end
        gram = struct.calcsize(HEADER + MORE) + struct.calcsize(HYBRID_MORE[0])
        start = struct.unpack_from('<q', top, gram)[0] if kind == 4 else 0
        if same and done <= count:
            clear(count, at, start or size)
        end, done = at, max(done, count)
        if start:  # the pages of the n-grams follow
            write(bytes(-at % PAGE), at)
            at += -at % PAGE
            struct.pack_into('<q', top, gram, at)
            step = 1 << 24 if not same else min(1 << 24, start - at)
            need(step > 0, 'the experts do not get smaller')
            for x in range(start + (done - count) * step, size, step):
                b = os.pread(a, min(step, size - x), x)
                if same and at + x - start + len(b) > free:
                    clear(count + (x - start) // step, end, x)
                write(b, at + x - start)
            if same:
                clear(count + -(-(size - start) // step), end, size)
            size = at + size - start
        else:
            size = (at + 1024 + PAGE - 1) // PAGE * PAGE
            write(bytes(size - at), at)  # what follows is zero
        struct.pack_into('<q', top, 24, int(packed))
        struct.pack_into('<q', top, 88, size)
        write(new.tobytes(), directory)
        f.truncate(size)
        if same:
            settle(f)
        write(top, 0)
        if same:
            settle(f)
    os.close(a)
    if same:
        finish(target, far)
        os.remove(notes)
    else:
        seal(temporary, far, checksum)
        os.replace(temporary, target)
    return size


def finish(path, far):
    seal(path, far, checksum)
    with open(path, 'r+b') as f:
        settle(f)


def verify(path, m):
    """Opens a file, which checks all numbers, and compares its matrices, except those of the experts, with the source.
    The packer has read back every matrix already."""
    dll = library()
    h = dll.zd_open(str(path).encode(), 0, 0, 0)
    if not h:
        raise Error('verification: ' + last_error())
    try:
        jobs = [(-1, 0, m['table'][0])] + ([(-1, 1, m['first'][0])] if m.get('first') else [])
        jobs += [(-1, 2 + i, x[0]) for i, x in enumerate(m['hybrid']['last'][:2])] if m.get('hybrid') else []
        for layer, i, w in jobs + [(l, i, x[0]) for l, y in enumerate(m['layers']) for i, x in enumerate(y['m']) if x]:
            k, n = w.shape
            o = np.empty((n // 32, k // 4, 32, 4), 'i2')
            need(not dll.zd_unfold(h, layer, i, o.ctypes.data), 'verification')
            for p in range(n // 32):
                same = np.array_equal(o[p].transpose(0, 2, 1).reshape(k, 32), w[:, 32 * p:32 * p + 32])
                need(same, f'verification of layer {layer}, matrix {i}')
    finally:
        dll.zd_close(h)
