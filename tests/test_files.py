"""Damaged files are refused, and files that lie about their structure cannot make the engine leave its memory."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synthetic
import zerodram as zd
from zerodram import convert as cv
from zerodram import guesses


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
