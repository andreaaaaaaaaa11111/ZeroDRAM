"""Damaged files are refused, and files that lie about their structure cannot make the engine leave its memory."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synthetic
import zerodram as zd
from zerodram import convert as cv
from zerodram import guesses, large

EXPERTS = 2 * 32  # of the synthetic files with two layers


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.path = self.dir / 'm.zdram'

    def refused(self, content, memory):
        self.path.write_bytes(content)
        with self.assertRaises(zd.Error):
            zd.Model(self.path, 1, memory=memory).close()

    def test_checksum(self):
        rng = np.random.default_rng(0)
        synthetic.compact(self.path, text=synthetic.tokenizer(rng)[0])
        good = self.path.read_bytes()
        for memory in (0, 1):
            for at in np.r_[rng.integers(0, len(good), 60), len(good) - 1, 4095, 4096]:
                bad = bytearray(good)
                bad[at] ^= 1 << int(rng.integers(8))
                self.refused(bad, memory)
            for size in (0, 10, 300, 4096, len(good) // 2, len(good) - 1):
                self.refused(good[:size], memory)
            self.refused(good + b'x', memory)
            self.path.write_bytes(good)
            zd.Model(self.path, 1, memory=memory).close()
        for path in (self.dir / 'none', self.dir):
            with self.assertRaises(zd.Error):
                zd.Model(path)

    def test_large(self):
        """Damage of an expert, or of the first token table, is found when a token needs it. The rest is checked before."""
        rng = np.random.default_rng(3)
        ids = rng.integers(0, 1024, 40)
        synthetic.large(self.path, seed=3, layers=2, text=synthetic.tokenizer(rng, modern=True)[0])
        good = self.path.read_bytes()
        far, first, directory = self.places(good)
        with zd.Model(self.path, 2) as m:
            want = m.session(50).append(ids).tobytes()
        for memory in (0, 1):
            for at in np.r_[rng.integers(0, far, 40), far - 1]:
                bad = bytearray(good)
                bad[at] ^= 1 << int(rng.integers(8))
                self.refused(bad, memory)
            self.refused(good[:-1], memory)
            for at in rng.integers(far, len(good), 60):
                bad = bytearray(good)
                bad[at] ^= 1 << int(rng.integers(8))
                self.path.write_bytes(bad)
                with zd.Model(self.path, 2, memory=memory) as m, m.session(50) as s:
                    try:  # nobody needs some of these bytes
                        self.assertEqual(s.append(ids).tobytes(), want)
                    except zd.Error as e:
                        self.assertIn('damaged', str(e))
                        self.assertEqual(len(s), 0)

    def test_small_scales(self):
        """The scales of real models are often below 1e-6, where half precision has few digits left. The file is the same."""
        for shape in (dict(experts=0), dict(kv=2, heads=4, share=.1)):
            m, rng = synthetic.large(self.path, 5, **shape), np.random.default_rng(0)
            want = self.path.read_bytes()
            smaller = lambda: 2.**-rng.integers(15, 30)

            def shrink(matrix, input, hidden=1.):
                w, kind, scale, bias = matrix
                f = np.where(np.arange(len(scale)) & 16, hidden, 1)
                return w, kind, scale.astype('d') / input * f, bias.astype('d') * f

            experts, each = iter(m['experts']), []
            for l in m['layers']:
                a, o, h, u = (smaller() for _ in range(4))
                b = l['m']
                b[:2] = shrink(b[0], a), shrink(b[1], o)
                b[2:] = [shrink(b[2], h, u), shrink(b[3], u)] if 'zd' in l else [shrink(b[2], h)]
                for f, names in (a, 'n1 z1'), (o, 'ao zo'), (h, 'n2 z2'), (u, 'zd'), (1 / 64, 'nq'), (64, 'nk'):
                    l.update({k: l[k].astype('d') * f for k in names.split() if k in l})
                for _ in range(m['count']):
                    (gate, down, mean), u = next(experts), smaller()
                    each.append(large.expert(shrink(gate, h, u), shrink(down, u), mean * u))
            synthetic.write_large(self.path, m, each, 512)
            self.assertEqual(self.path.read_bytes(), want)

    def test_older(self):
        """Files of version 2.0 differ in the numbers that say how often an expert is used: they have none."""
        rng = np.random.default_rng(6)
        ids = rng.integers(0, 1024, 40)
        synthetic.large(self.path, seed=6, layers=2, text=synthetic.tokenizer(rng, modern=True)[0])
        with zd.Model(self.path, 2) as m:
            want = m.session(50).append(ids).tobytes()
        content = bytearray(self.path.read_bytes())
        far, _, directory = self.places(content)
        entries = np.frombuffer(content, [('at', '<i8'), ('rest', '<i8')], EXPERTS, directory)
        self.assertGreater((entries['at'] % large.PAGE).max(), 0)
        entries['at'] &= -large.PAGE
        struct.pack_into('<q', content, 8, 6)
        for version, fine in (6, True), (5, False), (8, False):
            struct.pack_into('<q', content, 8, version)
            self.path.write_bytes(content)
            cv.seal(self.path, far, large.checksum)
            if not fine:
                self.refused(self.path.read_bytes(), 1)
                continue
            for memory in (0, 1, 1e8):
                with zd.Model(self.path, 2, memory=memory) as m:
                    self.assertEqual(m.session(50).append(ids).tobytes(), want)

    @staticmethod
    def places(content):
        """Of a large file: where the parts begin that are checked later, the places of the first table and of the
        experts."""
        more = struct.unpack_from('<' + large.MORE, content, struct.calcsize(cv.HEADER))
        return more[3], more[4], more[8]

    def test_storages(self):
        """The two storages of a compact file can be made from each other without a trace."""
        text = synthetic.tokenizer(np.random.default_rng(5))[0]
        for small in (True, False):
            other, again = self.dir / 'other', self.dir / 'again'
            theta = (1e4, 130000.)[small]
            synthetic.compact(self.path, seed=5, small=small, text=text, theta=theta)
            synthetic.compact(other, seed=5, small=not small, text=text, theta=theta)
            model, positions, section, note = cv.read_compact(self.path)
            self.assertEqual(model['theta'], theta)
            cv.write_compact(again, model, positions, small=not small, text=section, note=note or None)
            self.assertEqual(again.read_bytes(), other.read_bytes())

    def test_wrong_structure(self):
        """Changed bytes under a correct checksum: refused, or used without harm. Meant to run with the address
        sanitizer too."""
        rng = np.random.default_rng(1)
        ids, opened = rng.integers(0, 1024, 40), 0
        for make, small in ((m, s) for m in (synthetic.compact, synthetic.exact) for s in (True, False)):
            make(self.path, seed=2, layers=2, small=small, text=synthetic.tokenizer(rng)[0])
            guesses.attach(self.path, self.path, guesses.pack(rng.integers(0, 1024, (9, 99)), 1024))
            good = self.path.read_bytes()
            numbers = struct.calcsize(cv.HEADER)
            rest = struct.unpack(cv.HEADER, good[:numbers])[12]  # everything behind the panels
            parts = (8, numbers - 32), (cv.FIRST, rest), (rest, len(good))
            large = 0, -1, 1, 2**31, 2**62, -2**63, len(good), rest, cv.FIRST
            for i in range(220):
                bad = bytearray(good)
                for _ in range(int(rng.integers(1, 4))):
                    at = int(rng.integers(*parts[i % 3]))
                    if rng.random() < .5:
                        at = at // 8 * 8
                        value = int(rng.choice([*large, int(rng.integers(0, len(good)))]))
                        bad[at:at + 8] = struct.pack('<q', value)
                    else:
                        bad[at] = int(rng.integers(256))
                self.path.write_bytes(bad[:len(good)])
                cv.seal(self.path)
                opened += self.use(ids, 1 + i % 2, i % 4 == 3)
        self.assertGreater(opened, 50)  # many changes only touch values, so the test does reach the kernels

    def test_wrong_structure_large(self):
        """The same for large models. The checksums of the experts and of the first token table are correct too."""
        rng = np.random.default_rng(2)
        ids, opened, numbers = rng.integers(0, 1024, 40), 0, struct.calcsize(cv.HEADER)
        for shape in {}, dict(experts=0), dict(two=False):
            synthetic.large(self.path, seed=4, layers=2, text=synthetic.tokenizer(rng, modern=True)[0], **shape)
            good = self.path.read_bytes()
            far, first, directory = self.places(good)
            small = struct.unpack_from(cv.HEADER, good)[12]
            parts = [(8, numbers - 32), (numbers, numbers + struct.calcsize('<' + large.MORE)), (cv.FIRST, small),
                     (small, far), (small, far)] + [(far, len(good))] * (far < len(good))
            values = 0, -1, 1, 2**31, 2**62, -2**63, len(good), far, small, cv.FIRST, large.PAGE
            for i in range(300):
                bad = bytearray(good)
                for _ in range(int(rng.integers(1, 4))):
                    at = int(rng.integers(*parts[i % len(parts)]))
                    if rng.random() < .5:
                        at, value = at // 8 * 8, int(rng.choice([*values, int(rng.integers(0, len(good)))]))
                        bad[at:at + 8] = struct.pack('<q', value)
                    else:
                        bad[at] = int(rng.integers(256))
                bad = bad[:len(good)]
                self.repair(bad, len(good), first, directory)
                self.path.write_bytes(bad)
                cv.seal(self.path, far, large.checksum)
                opened += self.use(ids, 1 + i % 2, i % 4 == 3)
        self.assertGreater(opened, 200)

    @staticmethod
    def repair(b, size, first, directory):
        """Writes correct checksums of what is checked late."""
        end = size
        if directory:
            entries = np.frombuffer(b, [('at', '<i8'), ('bytes', '<u4'), ('check', '<u4')], EXPERTS, directory)
            starts = entries['at'] & -large.PAGE
            for i, (at, count) in enumerate(zip(starts, entries['bytes'])):
                if 0 <= at <= size - int(count):
                    check = large.checksum(np.frombuffer(b, 'u1', int(count), int(at)))
                    struct.pack_into('<I', b, directory + 16 * i + 12, check)
            end = max(0, min(size, int(starts[0])))
        if first:
            starts = [int(x) * 16 - 256 for x in np.frombuffer(b, '<u4', 32, first)]
            for at, stop in zip(starts, [*starts[1:], end]):
                if 0 <= at and at + 64 < stop <= size:
                    struct.pack_into('<I', b, at, large.checksum(np.frombuffer(b, 'u1', stop - at - 64, at + 64)))

    def use(self, ids, threads, memory):
        """Calls everything that reads the file. Returns whether it could be opened."""
        opened = False
        try:
            with zd.Model(self.path, threads, memory=memory) as m:
                opened = True
                s = m.session(min(60, m.positions))
                h = s.append(ids[:min(40, m.positions)] % m.vocab)
                m.select(h, 3)
                h = s.append(ids[:1])
                m.select(np.stack([h] * 3), 9)
                for i in range(9):
                    m.guess(ids[i:i + 3] % m.vocab)
                m.decode(np.arange(m.vocab))
                m.encode('some text' * 9)
        except zd.Error:
            pass
        return opened


if __name__ == '__main__':
    unittest.main()
