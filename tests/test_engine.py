"""Every way to compute a result must give the same bits: storages, kernels, thread counts, splits, memory limits."""
import ctypes as C
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import synthetic
import zerodram as zd
from zerodram.convert import read_compact, write_compact
from zerodram.large import BOUNDED, FOURS, RAW

VOCAB = 1024

# Flags, threads, memory limit. Below 1 MB: the least limit plus this share of the file, so that some weights stay in
# memory.
WAYS = [(0, 1, 0), (0, 3, 0), (zd.NEON, 1, 0), (zd.NEON, 4, 0), (zd.SCALAR, 2, 0),
        (0, 1, 1), (0, 4, 1), (zd.NEON, 2, .5), (zd.SCALAR, 1, .75), (0, 3, .9), (0, 2, 1.4),
        (zd.DISK, 1, 0), (zd.DISK, 4, 1), (zd.DISK | zd.NEON, 3, 1), (zd.DISK | zd.SCALAR, 2, .5)]


def tokens(seed, n):
    return np.random.default_rng(seed).integers(0, VOCAB, n)


def opened(path, flags, threads, memory):
    """A model with one of the WAYS."""
    if 0 < memory < 1:
        with zd.Model(path, threads, flags, 1) as m:
            memory = m.stats()['least'] + memory * os.path.getsize(path)
    return zd.Model(path, threads, flags, memory)


def same(*arrays):
    return len({np.asarray(a).tobytes() for a in arrays}) == 1


def largest_error(got, want):
    """Of every row, relative to its largest number."""
    return np.abs(got - want).max(1) / np.abs(want).max(1)


def wired():
    """Bytes of this process that macOS cannot take away."""
    room = (C.c_uint64 * 64)()  # rusage_info_v0 is smaller
    if C.CDLL(None).proc_pid_rusage(os.getpid(), 0, room):
        raise OSError('no numbers about this process')
    return room[7]


def parts():
    """macOS: how many private mappings share an object, as parts of a larger mapping do."""
    system = C.CDLL(None)
    at, size, info = C.c_uint64(0), C.c_uint64(0), (C.c_uint8 * 80)()
    count = 0
    while True:
        depth, length = C.c_uint32(0), C.c_uint32(19)
        if system.mach_vm_region_recurse(C.c_uint32.in_dll(system, 'mach_task_self_'), C.byref(at), C.byref(size),
                                         C.byref(depth), info, C.byref(length)):
            return count
        tag, resident = (int.from_bytes(info[i:i + 4], 'little') for i in (20, 24))
        count += tag == 0 and resident > 0 and info[47] == 6  # SM_PRIVATE_ALIASED
        at.value += size.value


def prefers(case, path, prompts=False):
    """Tokens that take the experts in memory instead of better ones: this can change their states if the memory is small, but
    nothing else. prompts: these do without experts that count little."""
    ids = tokens(1, 100)

    def run(m):
        with m.session(100) as s:
            many = s.append(ids[:40])
            return many, np.stack([s.append([t]) for t in ids[40:]])

    with zd.Model(path, 2) as m:
        want = run(m)
    for memory, prefer in (0, 1), (1, 0), (1, 1), (1, 100):
        with case.subTest(prefer=prefer, memory=memory), zd.Model(path, 2, 0, memory, prefer=prefer) as m:
            many, few = run(m)
            free = not ((memory or synthetic.PACKED) and prefer)
            case.assertTrue(np.isfinite(many).all() and np.isfinite(few).all())
            case.assertEqual(same(many, want[0]), free or not prompts)
            case.assertEqual(same(few, want[1]), free)
    if prompts:  # the few tokens after an exact prompt
        with zd.Model(path, 2, 0, 1) as m, m.session(100) as s:
            case.assertTrue(same(s.append(ids[:40]), want[0]))
            case.assertFalse(m.dll.zd_prefer(m.h, 1))
            case.assertFalse(same(np.stack([s.append([t]) for t in ids[40:]]), want[1]))
    for x in -1, 101:
        with case.assertRaises(zd.Error):
            zd.Model(path, prefer=x)


def start(threads):
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def splits(m, ids):
    """The same 75 tokens in calls of different sizes, alone and together with other sessions. Returns the hidden
    states."""
    one = m.session(400)
    states = np.stack([one.append([t]) for t in ids])
    whole, late, small, other = (m.session(200) for _ in range(4))
    ok = same(whole.append(ids), states[-1])
    late.append(ids[:33])
    ok &= same(zd.run([(late, ids[33:])])[0], states[33:])
    small.append(ids[:2])
    small.append(ids[2:4])
    ok &= same(small.append(ids[4:]), states[-1])
    ok &= same(whole.kv(), late.kv(), small.kv())
    other.append(ids[:9])
    first, second = zd.run([(one, ids[:5]), (other, ids[9:40])])
    ok &= same(second, states[9:40])
    # across several groups of 32 positions: 170 tokens at once, or in parts of 5, 150 and 20
    long = np.resize(ids, 170)
    far = [one.append(long)] + [one.append([t]) for t in ids[:9]]
    again = m.session(400)
    again.append(np.r_[ids, ids[:5]])
    again.append(long[:150])
    ok &= same(zd.run([(again, long[150:]), (whole, ids[:1])])[0][-1], far[0])
    ok &= same(zd.run([(again, ids[:2])])[0], np.stack(far[1:3]))
    return ok, states, [states, first, *far, one.kv(), whole.kv()]


def results(m, ids):
    """Everything that must not depend on the way: hidden states, caches, selections."""
    ok, states, out = splits(m, ids)
    h = np.concatenate([states[:14], synthetic.ties(states[14:28])])
    chosen = [m.select(h, 1), m.select(h, 7), *(m.select(x, 3) for x in h[9:19]), m.select(h, 20, False)]
    return ok, h, [np.asarray(x).tobytes() for x in out + [y for pair in chosen for y in pair]]


class Tools(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def model(self, kind='compact', **k):
        """Writes a random model. self.source: its numbers."""
        path = self.dir / f'{kind}-{len(os.listdir(self.dir))}.zdram'
        self.source = getattr(synthetic, kind)(path, **k)
        return path

    def failures(self, m, s, ids):
        s.rewind(0)
        s.append(ids[:7])
        before, stop = s.kv(), zd.Cancel()
        stop.set()
        with self.assertRaises(zd.Cancelled):
            s.append(ids, stop)
        for wrong in ([VOCAB], [-1], np.zeros(124, int), [], [1.5], [[1]]):
            with self.assertRaises(zd.Error):
                s.append(wrong)
        with self.assertRaises(zd.Error):
            s.rewind(8)
        with self.assertRaises(zd.Error):
            m.session(100000)
        self.assertEqual(len(s), 7)
        self.assertTrue(same(s.kv(), before))

    def tree(self, rng, m, other, old, n):
        ids, history = rng.integers(0, VOCAB, n), rng.integers(0, VOCAB, old)
        back = rng.integers(1, 1 + rng.choice([1, 3, 300]), n)
        parents = np.maximum(np.arange(n) - back, 0) - (np.arange(n) == 0)
        a, b, company = m.session(400), other.session(400), other.session(400)
        if old:
            a.append(history)
            b.append(history)
        nodes, want = [], []
        for t, p in zip(ids, parents):  # the tree as a family of sessions
            s = (nodes[p] if nodes else a).fork()
            want.append(s.append([t]))
            nodes.append(s)
        text = rng.integers(0, VOCAB, 7)
        got, x = zd.run([(b, ids, parents), (company, text)])
        self.assertTrue(same(got, np.stack(want)))
        self.assertTrue(same(x[-1], other.session(9).append(text)))
        self.assertEqual((len(b), len(company)), (old, 7))
        if old:
            self.assertTrue(same(a.kv(), b.kv()))
        way = [int(rng.integers(n))]
        while way[0]:
            way.insert(0, int(parents[way[0]]))
        b.keep(way)
        kept = nodes[way[-1]]
        self.assertEqual(len(b), len(kept))
        self.assertTrue(same(b.kv(), kept.kv()))
        self.assertTrue(same(b.append(text), kept.append(text)))
        with self.assertRaises(zd.Error):  # they are forgotten
            b.keep(way)

    def history(self, rng, a, b, room=400, steps=120):
        """The same random operations with two models."""
        pairs = [(a.session(room), b.session(room))]
        draw = lambda n: rng.integers(0, VOCAB, int(n))
        for _ in range(steps):
            at = int(rng.integers(len(pairs)))
            x, y = pairs[at]
            n, action = len(x), rng.random()
            if action < .35 and n < room:
                ids = draw(min(room - n, rng.choice([1, 1, 2, 3, 31, 32, 33, 64, 90])))
                self.assertTrue(same(x.append(ids), y.append(ids)))
            elif action < .6:  # several sessions in one pass
                some = [pairs[i] for i in rng.permutation(len(pairs))[:3] if len(pairs[i][0]) < room - 40]
                jobs = [draw(rng.integers(1, 40)) for _ in some]
                for got in zip(*(zd.run([(p[j], ids) for p, ids in zip(some, jobs)]) for j in (0, 1) if some)):
                    self.assertTrue(same(*got))
            elif action < .8:
                keep = int(rng.integers(max(0, n - 50) if rng.random() < .7 else 0, n + 1))
                x.rewind(keep)
                y.rewind(keep)
            elif action < .88 and len(pairs) < 6:
                pairs.append((x.fork(), y.fork()))
            elif action < .92 and len(pairs) > 1:
                x.close()
                y.close()
                pairs.pop(at)
                continue
            elif action < .96 and n < room - 40:
                ids, stop = draw(40), zd.Cancel()
                stop.set()
                for s in (x, y):
                    with self.assertRaises(zd.Cancelled):
                        s.append(ids, stop)
            self.assertEqual(len(x), len(y))
            if rng.random() < .2:
                self.assertTrue(same(x.kv(), y.kv()))


class Engine(Tools):
    def test_same_bits_compact(self):
        self.same_bits('compact', (0, 192, 1), (1, 192, 3), (4, 512, 1))

    def test_same_bits_exact(self):
        self.same_bits('exact', (2, 192, 1), (3, 192, 3))

    def test_same_bits_large(self):
        for seed, shape in enumerate(synthetic.SHAPES):
            self.same_bits_of('large', seed, [dict(seed=seed, **shape)])

    def same_bits(self, kind, *cases):
        for seed, dim, kv in cases:
            self.same_bits_of(kind, seed, [dict(seed=seed, dim=dim, kv=kv, small=small, layers=5 if dim < 500 else 2)
                                           for small in (True, False)])

    def same_bits_of(self, kind, seed, shapes):
        ids, want = tokens(seed, 75), None
        for shape in shapes:
            path = self.model(kind, **shape)
            for flags, threads, memory in WAYS:
                limit = memory if memory in (0, 1) else self.limit(path, threads, flags, memory)
                case = dict(kind=kind, flags=flags, threads=threads, memory=memory, **shape)
                with self.subTest(**case), zd.Model(path, threads, flags, limit) as m:
                    ok, h, got = results(m, ids)
                    self.assertTrue(ok, 'splits')
                    want = want or got
                    self.assertEqual([i for i, (a, b) in enumerate(zip(got, want)) if a != b], [])
                    packed = synthetic.PACKED and m.experts > 0 and not shape.get('ways', 0) & synthetic.FOURS
                    self.assertEqual(m.stats()['weights_held'] > 0, memory > 0 or packed)
                    if memory != 1:
                        self.selections(m, h)

    def limit(self, path, threads, flags, share):
        """A limit that keeps a part of the weights in memory."""
        with zd.Model(path, threads, flags, 1) as m:
            least, floor = m.stats()['least'], m.stats()['weights_held']
        limit = int(least + share * path.stat().st_size)
        with zd.Model(path, threads, flags, limit) as m:
            held = m.stats()['weights_held'] - floor
        self.assertGreater(held, 0)
        self.assertLessEqual(held, limit - least)
        return limit

    def selections(self, m, h):
        """The best tokens are those of the full list of scores, equal scores in the order of the token numbers."""
        full = m.scores(h)
        for k in (1, 7):
            ids, scores = m.select(h, k)
            best = np.stack([np.lexsort((np.arange(VOCAB), -x))[:k] for x in full])
            self.assertTrue(np.array_equal(ids, best) and np.array_equal(scores, np.take_along_axis(full, best, 1)))
        ids, scores = m.select(h, 20, False)
        self.assertLess(np.abs(scores - np.take_along_axis(full, ids.astype('i8'), 1)).max(), 3e-3 * np.abs(full).max())

    # An activation can be rounded to the other side in FP64, so errors are small, not zero.

    def test_compact_against_numpy(self):
        path, ids = self.model(seed=4, calm=True), tokens(4, 40)
        with zd.Model(path, 2) as m, m.session(100) as s:
            for layer, w in enumerate(self.source['layers']):
                for i, (q, _, _) in enumerate(w['m']):
                    k, n = q.shape
                    o = np.empty((n // 32, k // 4, 32, 4), 'i2')
                    self.assertFalse(m.dll.zd_unfold(m.h, layer, i, o.ctypes.data))
                    self.assertTrue(np.array_equal(o.transpose(1, 3, 0, 2).reshape(k, n), q))
            h, reference = zd.run([(s, ids)])[0], synthetic.Reference(self.source)
            self.assertLess(np.median(largest_error(h, reference.run(ids))), .02)
            scores = reference.scores(h[-1].astype('d'))
            self.assertLess(np.abs(m.scores(h[-1]) - scores).max(), 1e-4 * np.abs(scores).max())

    def test_exact_against_numpy(self):
        path, ids = self.model('exact', seed=8, kv=3, layers=2), tokens(8, 70)
        reference = synthetic.ExactReference(self.source)
        want = reference.run(ids)
        for flags, memory in ((0, 0), (zd.DISK, 1)):
            with zd.Model(path, 2, flags, memory) as m, m.session(100) as s:
                h = np.concatenate([zd.run([(s, ids[:50])])[0], *(s.append([i])[None] for i in ids[50:])])
                self.assertLess(np.median(largest_error(h, want)), .02)
                cache = s.kv()[0]  # the first layer has no earlier roundings that could differ
                for got, right in zip(cache, reference.cache):
                    self.assertLess(np.abs(got - right[0]).max(), 1e-5 * np.abs(got).max())
                ids_, scores = m.select(h, 1)
                full = np.stack([reference.scores(x.astype('d')) for x in h])
                small = 1e-5 * np.abs(full).max()
                self.assertLess(np.abs(np.take_along_axis(full, ids_.astype('i8'), 1)[:, 0] - full.max(1)).max(), small)
                self.assertLess(np.abs(scores[:, 0] - full.max(1)).max(), small)

    def test_large_against_numpy(self):
        """Large models: a single layer agrees closely, with several an input can be rounded to the other side."""
        for seed, shape in enumerate((dict(experts=0), dict(kv=2, heads=4, two=False), dict(head=64, heads=6, kv=3, share=.2),
                                      dict(head=64, heads=6, kv=3, ways=RAW | BOUNDED | FOURS, window=16), dict(ways=RAW, window=7),
                                      dict(ways=BOUNDED, two=False), dict(ways=FOURS))):
            for layers, most in ((1, 1e-3), (3, .04)):
                path, ids = self.model('large', seed=seed, layers=layers, calm=True, **shape), tokens(seed, 40)
                reference = synthetic.LargeReference(self.source)
                want = reference.run(ids)
                with zd.Model(path, 2) as m, m.session(100) as s:
                    h = zd.run([(s, ids)])[0]
                    self.assertLess(np.median(largest_error(h, want)), most)
                    scores = reference.scores(h[-1].astype('d'))
                    self.assertLess(np.abs(m.scores(h[-1]) - scores).max(), 1e-4 * np.abs(scores).max())
                    self.numbers(m)

    def numbers(self, m):
        """All weights of a large file as the engine reads them."""
        x = self.source
        want = [(-1, 0, x['table'][0])] + ([(-1, 1, x['first'][0])] if x['first'] else [])
        want += [(l, i, w[0]) for l, f in enumerate(x['layers']) for i, w in enumerate(f['m'])]
        want += [(e // x['count'], 4 + 2 * (e % x['count']) + i, w[0]) for e, parts in enumerate(x['experts'])
                 for i, w in enumerate(parts[:2])]
        for layer, i, w in want:
            k, n = w.shape
            o = np.empty((n // 32, k // 4, 32, 4), 'i2')
            self.assertFalse(m.dll.zd_unfold(m.h, layer, i, o.ctypes.data))
            self.assertTrue(np.array_equal(o.transpose(1, 3, 0, 2).reshape(k, n), w))

    def test_skip(self):
        """The share that a caller names works like the one of the file, and the larger one counts."""
        shape, ids = dict(seed=3, layers=2, calm=True), tokens(3, 60)
        path, other = self.model('large', share=.2, **shape), self.model('large', **shape)
        run = lambda path, *a, **k: self.states(path, ids, *a, **k)
        want = run(path)
        self.assertFalse(same(run(other), want))
        for memory in 0, 1:
            self.assertTrue(same(run(other, 2, 0, memory, skip=.2), want))
            self.assertTrue(same(run(path, 2, 0, memory, skip=.1), want))
        self.assertFalse(same(run(path, skip=.24), want))
        for path, skip in (path, .25), (path, -.1), (self.model(), .1), (self.model('large', experts=0), .1):
            with self.assertRaises(zd.Error):
                zd.Model(path, skip=skip)

    def test_prefer(self):
        prefers(self, self.model('large', seed=3, calm=True))
        for path in self.model(), self.model('large', experts=0):
            with self.assertRaises(zd.Error):
                zd.Model(path, prefer=1)

    def states(self, *a, **k):
        path, ids, *a = a
        with zd.Model(path, *a, **k) as m, m.session(len(ids)) as s:
            return zd.run([(s, ids)])[0]

    @unittest.skipUnless(platform.machine() == 'x86_64', 'for x86-64')
    def test_newer_cpus(self):
        """The kernels for AVX-VNNI and AVX-512, if this CPU has the instructions."""
        paths = [self.model(seed=1), self.model('exact', seed=2),
                 *(self.model('large', seed=3 + i, **synthetic.SHAPES[i]) for i in (0, 2, 5, 7))]
        code = ('import hashlib, sys, test_engine as t\n'
                'for path in sys.argv[1:]:\n'
                '    with t.zd.Model(path, 3) as m:\n'
                '        ok, h, all = t.results(m, t.tokens(4, 75))\n'
                '        print(m.tier, ok, hashlib.sha256(b"".join(all)).hexdigest())\n')
        lines = {}
        for name in ('avx2', 'avxvnni', 'avx512'):
            out = subprocess.run([sys.executable, '-c', code, *map(str, paths)], capture_output=True, text=True, check=True,
                                 env=dict(os.environ, ZERODRAM_CPU=name)).stdout.splitlines()
            lines[out[0].split()[0]] = [x.split(' ', 1)[1] for x in out]
        print('kernels:', *lines, end=' ')
        self.assertIn('avx2', lines)
        self.assertTrue(all(x == lines['avx2'] and all(y.startswith('True') for y in x) for x in lines.values()))

    def test_large_vocabulary(self):
        """Numbers of tokens that do not fit into 16 bits, also after a change of the storage."""
        path, other = self.model(seed=9, vocab=65664, layers=1, calm=True), self.dir / 'other.zdram'
        model, positions, text, note = read_compact(path)
        write_compact(other, model, positions, small=False, text=text, note=note)
        ids, reference = np.array([65663, 0, 65536, 65535, 7]), synthetic.Reference(self.source)
        want = reference.run(ids)
        for p in (path, other):
            with zd.Model(p, 2) as m, m.session(9) as s:
                h = zd.run([(s, ids)])[0]
                self.assertLess(np.median(largest_error(h, want)), .02)
                full = np.stack([reference.scores(x.astype('d')) for x in h])
                got = np.take_along_axis(full, m.select(h, 3)[0].astype('i8'), 1)
                self.assertLess(np.abs(got - np.sort(full, 1)[:, :-4:-1]).max(), 1e-4 * np.abs(full).max())

    def test_sessions(self):
        """Copies, shorter histories, calls that fail."""
        for kind, shape in ('compact', {}), ('exact', {}), ('large', {}), ('large', synthetic.SHAPES[5]):
            path, ids = self.model(kind, seed=5, **shape), tokens(5, 120)
            for flags, memory in ((0, 0), (0, 1), (zd.DISK, 0), (zd.DISK, 1)):
                with zd.Model(path, 3, flags, memory) as m:
                    whole = m.session(130).append(ids)
                    short = m.session(130).append(np.r_[ids[:50], ids[60:90]])
                    s = m.session(130)
                    s.append(ids[:50])
                    copy = s.fork()
                    self.assertTrue(same(s.append(ids[50:]), whole))
                    self.assertTrue(same(copy.append(ids[60:90]), short))
                    self.assertEqual((len(s), len(copy)), (120, 80))
                    s.rewind(50)
                    self.assertTrue(same(s.append(ids[60:90]), short))
                    second = copy.fork()
                    copy.close()
                    second.rewind(33)
                    self.assertTrue(same(second.append(np.r_[ids[33:50], ids[60:90]]), short))
                    self.failures(m, s, ids)
                with zd.Model(path, 3, flags | zd.FAULT, memory) as m:  # the first call fails in the second layer
                    s = m.session(130)
                    with self.assertRaises(zd.Error):
                        s.append(ids)
                    self.assertEqual(len(s), 0)
                    self.assertTrue(same(s.append(ids), whole))

    def test_branches(self):
        """Every token of a tree gets the state that it has alone, any way can be kept, and nothing else changes."""
        rng = np.random.default_rng(12)
        for kind, shape in (('compact', {}), ('exact', dict(kv=3)), ('large', dict(kv=2, heads=4)), ('large', synthetic.SHAPES[5]),
                            ('large', dict(experts=0, ways=RAW, window=33))):
            path = self.model(kind, seed=12, **shape)
            with zd.Model(path, 2) as m:
                for i, (flags, threads, memory) in enumerate(WAYS):
                    with self.subTest(kind=kind, way=i), opened(path, flags, threads, memory) as other:
                        for old, n in ((0, 9), (5, 2), (31, 1 + i), (32, 33), (60, 90 - i), (63, 249), (100 + i, 20)):
                            self.tree(rng, m, other, old, n)

    def test_random_histories(self):
        """The same random operations with the cache in memory and in a file."""
        for seed in range(24):
            kind, kv = ('compact', 'exact', 'large', 'large')[seed // 6], (1, 3)[seed % 2]
            shape = dict(heads=2 * kv, experts=(0, 32)[seed % 4 > 0]) if kind == 'large' else {}
            if seed >= 18:
                shape |= dict(ways=RAW | (BOUNDED | FOURS) * (seed % 4 > 0), window=(5, 16, 48, 128, 47, 1)[seed - 18])
            path = self.model(kind, seed=seed, kv=kv, layers=(1, 2, 3)[seed % 3], **shape)
            with zd.Model(path, 1 + seed % 4) as a, zd.Model(path, 1 + seed % 3, zd.DISK, seed % 2) as b:
                self.history(np.random.default_rng(100 + seed), a, b)

    def test_room_in_the_limit(self):
        """Experts give up memory for conversations. Only what has no room goes into the file, and nothing changes."""
        for seed, shape in enumerate((dict(kv=2, heads=4), synthetic.SHAPES[3], synthetic.SHAPES[4], synthetic.SHAPES[5])):
            path, ids = self.model('large', seed=30 + seed, layers=2 + seed, **shape), tokens(seed, 300)

            def filed(limit):
                with zd.Model(path, 2, zd.DISK, limit) as m, m.session(400) as s:
                    before = m.stats()['weights_held']
                    s.append(ids)
                    # What the conversation has got is missing for the experts.
                    self.assertLessEqual(m.stats()['weights_held'] + s.size() - s.filed(), before + (1 << 14))
                    return s.filed() / s.size()

            with zd.Model(path, 2, zd.DISK, 1) as m:
                low = m.stats()['least']
            high = low + 3 * os.path.getsize(path)
            self.assertGreater(filed(low), .85)
            self.assertEqual(filed(high), 0)
            some = []
            while len(some) < 3:
                middle = (low + high) // 2
                part = filed(middle)
                some += [middle] if .1 < part < .8 else []
                low, high = (middle, high) if part > .4 else (low, middle)
                self.assertGreater(high - low, 1000)
            with zd.Model(path, 3) as a:
                for i, limit in enumerate((*some, low + 3 * os.path.getsize(path))):
                    with zd.Model(path, 1 + i, zd.DISK, limit) as b:
                        self.history(np.random.default_rng(200 + 10 * seed + i), a, b)

    def test_power(self):
        """With less power the results stay the same. By itself the engine draws less when the chip is warm, or without sensors when it
        has used much energy, and full power again after a pause."""
        warm, apple = zd.core.library().zd_warm, sys.platform == 'darwin' and platform.machine() == 'arm64'
        self.addCleanup(zd.power, 'full')
        self.addCleanup(warm, 0, 0)
        ids, want = tokens(9, 60), set()
        with zd.Model(self.model('large', seed=60, **synthetic.SHAPES[2]), 4, memory=1) as m, m.session(100) as s:

            def low(joules=0, degrees=-1, wait=.25):
                """Some passes, as if so much energy had been used since the last ones, and as if the chip had this temperature. Do they
                run with less power at the end?"""
                warm(joules, degrees)
                time.sleep(wait)
                s.rewind(0)
                want.add(s.append(ids[:-4]).tobytes() + b''.join(s.append([i]).tobytes() for i in ids[-4:]))
                self.assertEqual(len(want), 1)
                return zd.power()

            self.assertFalse(low())
            for mode, expected in (('cool', apple), ('full', False), ('cool', apple)):
                zd.power(mode)
                self.assertEqual(low(), expected)
            zd.power('auto')
            at_rest = low(-1e6)  # True if the system is hot or saves energy
            self.assertEqual([low(1000), low(100), low(100)], 3 * [apple])  # as if a pass had drawn some hundred watts
            self.assertEqual(low(-3000), at_rest)
            for i in range(12):  # another step in the middle of a pass
                low(100 * (-1)**i, wait=.11)

            def after(degrees):  # a pause, then the sensors have some time to answer
                low(0, degrees, 1.1)
                time.sleep(.2)
                return low(0, degrees)

            self.assertEqual(after(40), at_rest)
            hot = [low(4, 90) for _ in range(12)]  # it needs some seconds to see that
            self.assertEqual((hot[-1], after(90), after(40)), (apple, apple, at_rest))
            with self.assertRaises(ValueError):
                zd.power('much')

    def test_pressure(self):
        """When the system needs memory, the buffer for experts gets smaller, down to what a pass needs. Later it grows
        again. The results stay the same."""
        press = zd.core.library().zd_press
        ids = tokens(8, 60)
        for seed, shape in enumerate(synthetic.SHAPES[2:]):
            path = self.model('large', seed=50 + seed, **shape)
            with zd.Model(path, 1) as m, m.session(100) as s:
                want = s.append(ids)
            with zd.Model(path, 2, 0, 1) as m:
                least = m.stats()['least']
            with zd.Model(path, 2, 0, least + .7 * os.path.getsize(path)) as m, m.session(100) as s:
                held = lambda: (s.rewind(0), self.assertTrue(same(s.append(ids), want)), m.stats()['weights_held'])[-1]
                whole = held()
                press(1 << 30, 200)
                sizes = [held()]
                # The engine's own look at the system goes on meanwhile. On a slow machine it takes back some of these steps.
                while len(sizes) < 21 or len(sizes) < 90 and sizes[-1] >= .7 * whole:
                    press(1 << 30, 1100)
                    sizes.append(held())
                self.assertLess(sizes[2], whole)  # at first a Mac may take pages that the buffer has held
                self.assertLess(sizes[-1], .7 * whole)
                self.assertEqual(sizes, sorted(sizes, reverse=True))
                press(0, 40_000_000)  # a quiet time
                sizes = []
                while len(sizes) < 90 and (not sizes or sizes[-1] < whole):
                    press(0, 1100)
                    sizes.append(held())
                self.assertEqual(sizes, sorted(sizes))
                self.assertEqual(sizes[-1], whole)

    @unittest.skipUnless(sys.platform == 'darwin' and not synthetic.PACKED, 'only then the buffer consists of pages of the file')
    def test_held(self):
        """macOS cannot take the pages of experts while the engine works, unless it needs memory. After a pause it can."""
        press, ids = zd.core.library().zd_press, tokens(8, 60)
        path = self.model('large', seed=90, dim=512, hidden=1024, experts=32, layers=2)
        with zd.Model(path, 2, 0, 1) as m:
            least = m.stats()['least']
        before = wired()

        def waits(good):
            for _ in range(400):
                if good(wired() - before):
                    return
                time.sleep(.01)
            self.fail(wired() - before)
        size = os.path.getsize(path)
        with zd.Model(path, 2, 0, least + .7 * size) as m, m.session(100) as s:
            def work():
                s.rewind(0)
                self.assertTrue(same(s.append(ids), want))
            want = s.append(ids)
            waits(lambda n: n > .5 * size)
            press(1 << 30, 1100)
            work()
            waits(lambda n: n < .1 * size)
            press(0, 40_000_000)
            for _ in range(80):
                press(0, 1100)
                work()
            time.sleep(.3)  # it does not take what was used just before
            work()
            waits(lambda n: n > .5 * size)
            press(0, 1000 * 60 * 6)
            waits(lambda n: n < .1 * size)
            time.sleep(.3)
            work()
            waits(lambda n: n > .1 * size)
        self.assertLess(wired() - before, 1 << 20)

    def test_histories_under_pressure(self):
        """The same while other programs need memory at random times, also for the conversations."""
        press, stop = zd.core.library().zd_press, threading.Event()

        def others():
            rng = np.random.default_rng(1)
            while not stop.wait(.0005):
                press(int(rng.choice([0, 0, 0, 1 << 30])), int(rng.choice([1100, 40_000_000])))
        t = threading.Thread(target=others)
        t.start()
        try:
            for seed, shape in enumerate(synthetic.SHAPES[2:]):
                path = self.model('large', seed=60 + seed, **shape)
                with zd.Model(path, 2, zd.DISK, 1) as m:
                    least = m.stats()['least']
                with zd.Model(path, 1) as a, zd.Model(path, 3, zd.DISK, least + .8 * os.path.getsize(path)) as b:
                    self.history(np.random.default_rng(300 + seed), a, b)
        finally:
            stop.set()
            t.join()

    @unittest.skipUnless(sys.platform == 'darwin', 'only macOS keeps such pages')
    def test_memory_comes_back(self):
        """macOS keeps the pages of a mapping that was replaced in part, without counting them for the process."""
        path = self.model('large', seed=70, dim=512, hidden=1024, experts=32, layers=2)
        with zd.Model(path, 2, 0, 1) as m:
            least = m.stats()['least']
        before = parts()
        with zd.Model(path, 2, 0, least + .3 * os.path.getsize(path)) as m, m.session(100) as s:
            for seed in range(10):
                s.rewind(0)
                s.append(tokens(seed, 5))
                self.assertLessEqual(parts(), before)
            self.assertGreater(m.stats()['experts_read'], 64)

    def test_full_disk(self):
        """A write that fails changes nothing: the session keeps its length and can go on."""
        for kind in ('compact', 'exact', 'large'):
            r = subprocess.run([sys.executable, '-c', FULL_DISK, self.model(kind, seed=7)], capture_output=True,
                               text=True, timeout=60)
            self.assertEqual(r.stdout, 'fine\n', r.stderr)

    def test_threads(self):
        """Callers that share a model, also one session, and answers that do not depend on the company."""
        ids = tokens(6, 60)
        for kind, flags, memory in ((k, f, m) for k in ('compact', 'exact', 'large') for f in (0, zd.DISK) for m in (0, 1)):
            with zd.Model(self.model(kind, seed=6), 2, flags, memory) as m:

                def answer(split):
                    with m.session(200) as s:
                        s.append(ids[:split])
                        h = s.append(ids[split:])
                        best, scores = m.select(s.append(ids[:1]), 5)
                    return h.tobytes(), best.tobytes(), scores.tobytes()

                want, bad = answer(30), []
                work = lambda split: bad.extend(split for _ in range(6) if answer(split) != want)
                start([threading.Thread(target=work, args=(i + 1,)) for i in range(5)])
                self.assertEqual(bad, [])
                with m.session(200) as one:
                    start([threading.Thread(target=one.append, args=(ids[:10],)) for _ in range(5)])
                    self.assertEqual(len(one), 50)


FULL_DISK = """
import resource, signal, sys
import numpy as np
import zerodram as zd

signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
ids = np.random.default_rng(0).integers(0, 1024, 300)
with zd.Model(sys.argv[1], 2) as a, zd.Model(sys.argv[1], 2, zd.DISK, 1) as b:
    x, y = a.session(400), b.session(400)
    assert x.append(ids[:70]).tobytes() == y.append(ids[:70]).tobytes()
    resource.setrlimit(resource.RLIMIT_FSIZE, (4096, resource.RLIM_INFINITY))
    for t in (ids[70:], ids[70:100]):
        try:
            y.append(t)
            raise SystemExit('no error')
        except zd.Error as e:
            assert 'temporary file' in str(e), e
        assert len(y) == 70
    resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    assert x.append(ids[70:]).tobytes() == y.append(ids[70:]).tobytes()
    assert x.kv().tobytes() == y.kv().tobytes()
    print('fine')
"""

if __name__ == '__main__':
    unittest.main()
