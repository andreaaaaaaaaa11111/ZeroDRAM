"""Packed experts: the same weights in smaller files, and those that do without the last bits of their weights. With
ZERODRAM_STORAGE=1 the tests of the other files have packed experts, too."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import hybrids
import synthetic
import zerodram as zd
from test_engine import same, tokens
from zerodram import large
from zerodram.large import repack

SHAPES = dict(large=(synthetic.large, dict(dim=256, hidden=512, experts=32, layers=2, head=64, heads=4)),
              small=(synthetic.large, dict(share=.15)),
              deep=(synthetic.deep, dict(dim=256, hidden=1024, ratios=(0, 4), positions=320)),
              hybrid=(hybrids.hybrid, dict(dim=256, hidden=1024, looks=(0, 1), positions=320)))


def states(m, ids):
    """A prompt, then passes with a few tokens each."""
    with m.session(300) as s:
        return np.concatenate([np.ravel(s.append(ids[a:b])) for a, b in zip([0, *range(90, 150, 2)], range(90, 152, 2))])


class Crash(Exception):
    """The power fails."""


class Disk:
    """Lets a conversion in its own file fail at the last-th step. What has not reached the disk by then is there or not,
    sector by sector."""
    def __init__(self, path, last, seed):
        self.paths, self.last, self.steps = [Path(path), Path(f'{path}.repack')], last, 0
        self.random = np.random.default_rng(seed)
        self.safe = {p: p.read_bytes() if p.exists() else b'' for p in self.paths}

    def settle(self, f):
        f.flush()
        self.steps += 1
        if self.steps == self.last:
            raise Crash
        p = Path(f.name)
        self.safe[p] = p.read_bytes()

    def crash(self):
        for p in self.paths:
            if not p.exists():
                continue
            old, now = self.safe[p], p.read_bytes()
            size = len(old if self.random.integers(2) else now)
            both = [np.frombuffer(x[:size].ljust(-(-size // 4096) * 4096, b'\0'), 'u1').reshape(-1, 4096) for x in (old, now)]
            some = self.random.integers(2, size=len(both[0]), dtype='?')
            p.write_bytes(np.where(some[:, None], *both).tobytes()[:size])


def gap(got, want):
    return np.abs(got - want).max() / np.abs(want).max()


class Packed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.box.name)
        for seed, (name, (make, shape)) in enumerate(SHAPES.items()):
            plain, packed = cls.folder / name, cls.folder / f'{name}-packed'
            make(packed if synthetic.PACKED else plain, seed + 40, **shape)
            if synthetic.PACKED:
                repack(packed, plain, False)
            else:
                repack(plain, packed)

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def test_both_ways(self):
        for name in SHAPES:
            plain, packed, back = (self.folder / x for x in (name, f'{name}-packed', 'back'))
            repack(packed, back, False)
            self.assertEqual(back.read_bytes(), plain.read_bytes(), name)
            with zd.Model(plain) as a, zd.Model(packed) as b:
                self.assertEqual(a.note(), b.note())
                self.assertEqual((a.experts, a.top, a.layers), (b.experts, b.top, b.layers))
                with self.assertRaises(zd.Error):
                    zd.Model(plain, rough=.1)
        size = lambda name: os.path.getsize(self.folder / name)
        self.assertLess(size('large-packed'), .97 * size('large'))
        with self.assertRaises(ValueError):
            repack(packed, back)

    def test_in_its_place(self):
        path = self.folder / 'same'
        path.write_bytes((self.folder / 'large').read_bytes())
        r = subprocess.run([sys.executable, '-m', 'zerodram', 'repack', path, path], check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(r.stdout), dict(bytes=os.path.getsize(path)))
        self.assertEqual(path.read_bytes(), (self.folder / 'large-packed').read_bytes())
        with self.assertRaises(ValueError):
            repack(path, path, False)

    def cut(self, name, steps, seed):
        """Converts a file with a power failure at each of these steps."""
        path = self.folder / 'cut'
        path.write_bytes((self.folder / name).read_bytes())
        for n, last in enumerate([*steps, 0]):
            disk = Disk(path, last, (seed, n))
            with mock.patch.object(large, 'settle', disk.settle):
                try:
                    repack(path, path)
                except Crash:
                    disk.crash()
                    continue
            break
        self.assertEqual(path.read_bytes(), (self.folder / f'{name}-packed').read_bytes(), (name, steps, seed))
        self.assertFalse(os.path.exists(f'{path}.repack'))
        return disk.steps

    def test_interrupted(self):
        for name in SHAPES:
            count = self.cut(name, [], 0)
            random = np.random.default_rng(len(name))
            for seed in range(4):
                self.cut(name, random.integers(1, count + 1, 3), seed)

    def test_notes_of_another_file(self):
        path = self.folder / 'twice'
        for last in 4, 12:
            path.write_bytes((self.folder / 'large').read_bytes())
            with mock.patch.object(large, 'settle', Disk(path, last, 1).settle), self.assertRaises(Crash):
                repack(path, path)
        path.write_bytes((self.folder / 'large').read_bytes())  # downloaded again
        repack(path, path)
        self.assertEqual(path.read_bytes(), (self.folder / 'large-packed').read_bytes())
        Path(f'{path}.repack').write_bytes(b'something')
        with self.assertRaises(ValueError):
            repack(path, path)

    def test_same_answers(self):
        ids = tokens(1, 150)
        for name in SHAPES:
            with zd.Model(self.folder / name, 3) as m:
                want = states(m, ids)
            path = self.folder / f'{name}-packed'
            for threads, flags, memory in (3, 0, 0), (1, 0, 1), (4, zd.NEON, 1), (2, 0, os.path.getsize(path) * 2 // 3), (2, zd.SCALAR, 1):
                with self.subTest(name=name, threads=threads, flags=flags, memory=memory):
                    with zd.Model(path, threads, flags, memory) as m:
                        self.assertTrue(same(states(m, ids), want))
                        self.assertGreater(m.stats()['experts_read'], 0)

    def test_without_the_last_bits(self):
        """Experts with a small share come without the last bits of their weights. This changes the states a bit, but not those
        of prompts, and as soon as an expert is needed completely its last bits follow."""
        ids = tokens(2, 150)
        for name in SHAPES:
            path = self.folder / f'{name}-packed'
            with zd.Model(self.folder / name, 3) as m:
                want = states(m, ids)
            dim = want.size // 31
            for memory in 1, os.path.getsize(path) * 2 // 3:
                with self.subTest(name=name, memory=memory), zd.Model(path, 3, 0, memory) as m:
                    moved = {0: [], 1: [], .3: []}  # bytes from the disk
                    # Which experts are read because of a guess depends on the time: the smallest of several numbers counts.
                    for share in (0, 1, .3, 0) + ((1, 0) * 3 if name == 'large' and memory == 1 else ()):
                        self.assertFalse(m.dll.zd_rough(m.h, share))
                        before = m.stats()['moved']
                        got = states(m, ids)
                        moved[share].append(m.stats()['moved'] - before)
                        self.assertTrue(same(got[:dim], want[:dim]))
                        self.assertTrue(np.isfinite(got).all())
                        if not share:
                            self.assertTrue(same(got, want))
                        else:
                            self.assertTrue(memory > 1 or not same(got, want))
                    if name == 'large' and memory == 1:
                        self.assertLess(min(moved[1]), .98 * min(moved[0]), moved)  # .87 on a quick computer, .95 on a slow one
            for share in -.1, 1.1:
                with self.assertRaises(zd.Error):
                    zd.Model(path, rough=share)

    def test_damage(self):
        """Every byte of a packed expert that matters has a checksum."""
        ids, rng = tokens(3, 150), np.random.default_rng(0)
        for name in SHAPES:
            good = (self.folder / f'{name}-packed').read_bytes()
            h = np.frombuffer(good, '<i8', 40)
            layers, count, at = int(h[4]), int(h[32]) + (name in ('deep', 'hybrid')), int(h[38])
            table = np.frombuffer(good, '<i8,<u4,<u4', layers * count, at)
            with zd.Model(self.folder / name, 3) as m:
                want = states(m, ids)
            found = 0
            for turn in range(8):
                bad = np.frombuffer(good, 'u1').copy()
                for place, size, _ in table.tolist():  # one bit in every expert
                    bad[(place & (1 << 43) - 16384) + int(rng.integers(size - 512))] ^= 1 << int(rng.integers(8))
                path = self.folder / 'bad'
                path.write_bytes(bad.tobytes())
                try:
                    with zd.Model(path, 3, 0, 1) as m:
                        self.assertTrue(same(states(m, ids), want))
                except zd.Error as e:
                    self.assertIn('damaged', str(e))
                    found += 1
            self.assertEqual(found, 8, name)


if __name__ == '__main__':
    unittest.main()
