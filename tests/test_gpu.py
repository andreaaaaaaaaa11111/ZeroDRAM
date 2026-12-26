"""Large models on a GPU: the same bits as on the CPU, whatever the memory. Without an NVIDIA GPU, an emulation
(cuda.hpp) takes its place. ZERODRAM_CUDA can name the library to test."""
import os
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import hybrids
import synthetic
import zerodram as zd
from synthetic import SHAPES
from test_deep import history
from test_engine import VOCAB, Tools, results, same, tokens

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 18  # the memory of the GPU is given out in parts of this size, or larger ones
folder = None


def setUpModule():
    global folder
    built = Path(zd.core.__file__).with_name('libzerodram_cuda.so')
    if os.environ.get('ZERODRAM_CUDA') or (built.exists() and shutil.which('nvidia-smi')):
        return
    folder = tempfile.TemporaryDirectory()
    path = f'{folder.name}/libzerodram_cuda.so'
    fast = ['-march=x86-64-v3'] if platform.machine() == 'x86_64' else []
    subprocess.run([os.environ.get('CXX', 'c++'), '-x', 'c++', '-std=c++20', '-O2', '-ffp-contract=off', *fast,
                    '-DZD_EMULATE="../tests/cuda.hpp"', '-shared', '-fPIC', ROOT / 'src/cuda.cu', '-o', path], check=True)
    os.environ['ZERODRAM_CUDA'] = path


def tearDownModule():
    if folder:
        folder.cleanup()
        del os.environ['ZERODRAM_CUDA']


class Gpu(Tools):
    def opened(self, path, threads=2, memory=0, chunks=None):
        """A model on the GPU. chunks: what it can use beyond the least memory, or no limit."""
        if chunks is None:
            return zd.Model(path, threads, 0, memory, gpu=0)
        with zd.Model(path, threads, 0, memory, gpu=0, gpu_memory=1) as m:
            least = m.stats()['gpu']
        m = zd.Model(path, threads, 0, memory, gpu=0, gpu_memory=least + chunks * CHUNK)
        self.assertLessEqual(m.stats()['gpu'], least + chunks * CHUNK)
        return m

    def test_same_bits(self):
        for seed, shape in enumerate(SHAPES):
            path, ids = self.model('large', seed=seed, **shape), tokens(seed, 75)
            if shape.get('ways'):  # like gpt-oss: only the experts of these can be there, see SomeExperts
                with self.assertRaisesRegex(zd.Error, 'cannot run this model'):
                    self.opened(path)
                continue
            with zd.Model(path, 3) as m:
                _, h, want = results(m, ids)
            for memory, chunks in ((0, None), (seed % 2, 40)):
                with self.subTest(shape=shape, memory=memory, chunks=chunks), self.opened(path, 2, memory, chunks) as m:
                    self.assertIn('cuda', m.tier)
                    ok, _, got = results(m, ids)
                    self.assertTrue(ok, 'splits')
                    self.assertEqual([i for i, (a, b) in enumerate(zip(got, want)) if a != b], [])
                    if m.experts:  # without a limit all of them are there from the start
                        self.assertEqual(m.stats()['experts_copied'] > 0, chunks is not None)

    def test_skip(self):
        path, ids = self.model('large', seed=4), tokens(4, 50)
        states = []
        for gpu in None, 0:
            for skip in 0, .15:
                with zd.Model(path, 2, gpu=gpu, skip=skip) as m, m.session(50) as s:
                    states.append(zd.run([(s, ids)])[0])
        self.assertTrue(same(states[0], states[2]) and same(states[1], states[3]))
        self.assertFalse(same(states[0], states[1]))
        with self.assertRaises(zd.Error):
            zd.Model(path, 2, gpu=0, prefer=1)

    def test_branches(self):
        rng = np.random.default_rng(3)
        for shape in (dict(kv=2, heads=4), dict(experts=0)):
            path = self.model('large', seed=12, layers=2, **shape)
            with zd.Model(path, 2) as m:
                for chunks in (None, 30):
                    with self.subTest(shape=shape, chunks=chunks), self.opened(path, chunks=chunks) as other:
                        for old, n in ((0, 9), (5, 2), (31, 3), (100, 40), (255, 4)):
                            self.tree(rng, m, other, old, n)

    def test_random_histories(self):
        for seed in range(4):
            path = self.model('large', seed=seed, kv=1 + seed % 2, heads=4, layers=1 + seed % 2, experts=(32, 0)[seed // 3])
            with zd.Model(path) as a, self.opened(path, chunks=None if seed % 2 else 60) as b:
                self.history(np.random.default_rng(seed), a, b, steps=60)

    def test_failures(self):
        path, ids = self.model('large', seed=5), tokens(5, 120)
        with self.opened(path) as m:
            s = m.session(130)
            self.failures(m, s, ids)
            with self.assertRaises(zd.Error):
                zd.Model(path, gpu=0, flags=zd.DISK)
        with self.assertRaisesRegex(zd.Error, 'only files of large models'):
            zd.Model(self.model('compact'), gpu=0)

    def test_full(self):
        """If conversations need all of the memory, a call fails and changes nothing."""
        path, ids = self.model('large', seed=8), tokens(8, 300)
        with zd.Model(path) as m:
            want = m.session(400).append(ids)
        with self.opened(path, chunks=0) as m:
            some = []
            with self.assertRaisesRegex(zd.Error, 'full'):
                for _ in range(20):
                    some.append(m.session(400))
                    self.assertTrue(same(some[-1].append(ids), want))
            self.assertGreater(len(some), 1)
            self.assertEqual(len(some[-1]), 0)
            some.pop(0).close()
            self.assertTrue(same(some[-1].append(ids), want))


class SomeExperts(unittest.TestCase):
    """The computer runs a model, and the GPU has the experts that are used most (files of kinds 3 and 4)."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_same_bits(self):
        """Wherever an expert is, and also while they are exchanged."""
        for kind, make in (('deep', synthetic.deep), ('hybrid', hybrids.hybrid)):
            path = Path(self.folder.name) / f'{kind}.zdram'
            make(path, 9, positions=2048, calm=True)
            ids = tokens(9, 700)
            with zd.Model(path, 3) as m, m.session(700) as s:
                want = np.concatenate([zd.run([(s, ids[i:i + 100])])[0] for i in range(0, 700, 100)])
            with zd.Model(path, 1, 0, 1, gpu=0, gpu_memory=1) as m:
                least, all_ = m.stats()['gpu'], (m.experts + 1) * m.layers
            for number, (memory, more) in enumerate(((0, None), (1, None), (0, 0), (1, 0), (1, all_ // 2))):
                limit = 0 if more is None else least + more * CHUNK
                with self.subTest(kind=kind, memory=memory, more=more), \
                        zd.Model(path, 1 + number % 3, 0, memory, gpu=0, gpu_memory=limit) as m:
                    self.assertIn('cuda', m.tier)
                    history(self, m, ids, want, np.random.default_rng(number), 2 if memory else 5)
                    count = m.stats()['experts_copied']
                    self.assertGreater(count, 7)
                    if more is None:
                        self.assertLessEqual(count, all_)
                    else:
                        self.assertLessEqual(m.stats()['gpu'], limit)


if __name__ == '__main__':
    unittest.main()
