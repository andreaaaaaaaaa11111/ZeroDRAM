"""Models with the layers of DeepSeek V4 (files of kind 3): four branches, older vectors for 4 or 128 tokens."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import synthetic
import test_server
import zerodram as zd
from test_engine import WAYS, largest_error, opened, prefers, same, tokens
from zerodram.large import expert
from zerodram.text import deepseek, named


def numbers(case, m, x, some, end=()):
    """All weights as the engine reads them. some: matrices of a layer before the experts. end: those after the layers."""
    E = x['count'] + 1
    want = [(-1, i, w[0]) for i, w in enumerate((x['table'], x['first'], *end))]
    want += [(l, i, w[0]) for l, f in enumerate(x['layers']) for i, w in enumerate(f['m']) if w]
    want += [(e // E, some + 2 * (e % E) + i, w[0]) for e, parts in enumerate(x['experts']) for i, w in enumerate(parts[:2])]
    for layer, i, w in want:
        k, n = w.shape
        o = np.empty((n // 32, k // 4, 32, 4), 'i2')
        case.assertFalse(m.dll.zd_unfold(m.h, layer, i, o.ctypes.data))
        case.assertTrue(np.array_equal(o.transpose(1, 3, 0, 2).reshape(k, n), w))


def history(case, m, ids, want, rng, most, steps=60):
    """Conversations grow by texts and by passes for several of them, are cut, copied and closed."""
    open_ = [m.session(700)]
    for _ in range(steps):
        i, what = rng.integers(len(open_)), rng.random()
        s = open_[i]
        n, left = len(s), len(ids) - len(s)
        if what < .3 and left:
            k = min(left, int(rng.integers(1, 300)))
            case.assertTrue(same(s.append(ids[n:n + k]), want[n + k - 1]))
        elif what < .7:
            some = [s for s in open_ if len(s) < 690 and rng.random() < .7]
            parts = [(s, ids[len(s):len(s) + int(rng.integers(1, 9 if rng.random() < .7 else 3))]) for s in some]
            before = [len(s) for s in some]
            for n, (_, x), h in zip(before, parts, zd.run(parts) if parts else []):
                case.assertTrue(same(h, want[n:n + len(x)]))
        elif what < .8:
            s.rewind(int(rng.integers(0, n + 1)) if rng.random() < .6 else max(0, n - int(rng.integers(8))))
        elif what < .92 and len(open_) < most:
            open_.append(s.fork())
        elif len(open_) > 1:
            open_.pop(i).close()
    for s in open_:
        s.close()


def text(seed):
    """A tokenizer with the chat format of DeepSeek V4."""
    _, texts, merges = synthetic.tokenizer(np.random.default_rng(seed), vocab=1024, missing=0, modern=True)
    names = [(len(texts) + i, s, i < 3) for i, s in enumerate((
        '<｜begin▁of▁sentence｜>', '<｜end▁of▁sentence｜>', '<｜▁pad▁｜>', '<think>', '</think>', '<｜User｜>', '<｜Assistant｜>'))]
    return named(texts, merges, names, frames=deepseek(names[0][1], names[1][1]), rules=2)


def crowd(case, path):
    """Conversations that are idle give their memory to others. The answers are those without a limit. path: of a model with
    this tokenizer."""
    Server = test_server.Server
    with zd.Model(path, 1, 0, 1) as m:
        least, one = m.stats()['least'] // 1_000_000 + 1, len(m.encode('Tell me more. '))
    ask = [Server.ask(f'{i} ' + 'Tell me more. ' * ((2500 + 400 * (i % 4)) // one), temperature=0, max_tokens=20) for i in range(8)]
    got = []
    for options in ((), ('--memory', str(least), '--sessions', '3')):
        Server.model = str(path)
        process = Server.start(*options)
        try:
            answers = [Server.call(a) for a in ask]
            with ThreadPoolExecutor(2) as pool:
                answers += pool.map(Server.call, ask[:4])
        finally:
            process.terminate()
            log = process.communicate(timeout=20)[1]
        case.assertEqual([s for s, _ in answers], [200] * len(answers), (answers, log))
        got.append([json.loads(a)['choices'][0]['message']['content'] for _, a in answers])
    case.assertEqual(*got)


class Deep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder, cls.models = tempfile.TemporaryDirectory(), {}

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def model(self, **shape):
        key = str(sorted(shape.items()))
        if key not in self.models:
            path = Path(self.folder.name) / f'{len(self.models)}.zdram'
            self.models[key] = path, synthetic.deep(path, **shape)
        path, self.source = self.models[key]
        return path

    def test_against_numpy(self):
        """With a single layer many tokens agree closely. In the others an input is rounded to the other side: a unit of a
        byte. With more layers this happens to all tokens."""
        for seed, (ratios, most, close) in enumerate((((0,), .02, .2), ((4,), .02, .1), ((128,), .02, .2),
                                                      ((0, 4, 128, 4), .08, 0))):
            for hashed in range(2):
                path, ids = self.model(seed=seed, ratios=ratios, hashed=hashed, share=.2, calm=True), tokens(seed, 280)
                reference = synthetic.DeepReference(self.source)
                want = reference.run(ids)
                with self.subTest(ratios=ratios, hashed=hashed), zd.Model(path, 2) as m, m.session(300) as s:
                    h = np.concatenate([zd.run([(s, x)])[0] for x in (ids[:150], ids[150:])])
                    error = largest_error(h, want)
                    self.assertLess(np.median(error), most)
                    self.assertGreaterEqual(np.mean(error < 1e-4), close)
                    numbers(self, m, self.source, 12)

    def test_small_scales(self):
        """See the test of the same name in test_files.py."""
        path = Path(self.folder.name) / 'small.zdram'
        m, rng = synthetic.deep(path, 5), np.random.default_rng(0)
        want, smaller = path.read_bytes(), lambda: 2.**-rng.integers(15, 30)

        def shrink(matrix, f):
            w, kind, scale, bias = matrix
            return w, kind, scale.astype('d') / f, bias

        experts, each = iter(m['experts']), []
        for l in m['layers']:
            for i, matrices in (2, [0]), (6, [1]), (8, range(2, 10)), (4, [11]):
                f = smaller()
                l['half'][i:i + 2] = (x.astype('d') * f for x in l['half'][i:i + 2])
                for j in matrices:
                    l['m'][j] = shrink(l['m'][j], f)
            for _ in range(m['count'] + 1):
                (gate, down, mean), u = next(experts), smaller()
                each.append(expert(shrink(gate, f), shrink(down, u), mean * u))
        synthetic.write_large(path, m, each, 1024)
        self.assertEqual(path.read_bytes(), want)

    def test_same_bits(self):
        """A token gets the same state in every way to come to it: alone, in a prompt, next to other texts, after a cut,
        in a copy."""
        path, ids = self.model(seed=9, positions=2048), tokens(9, 700)
        with zd.Model(path, 3) as m, m.session(700) as s:
            want = np.concatenate([zd.run([(s, ids[i:i + 100])])[0] for i in range(0, 700, 100)])
        for number, way in enumerate(WAYS):
            with self.subTest(way=way), opened(path, *way) as m:
                # A limit has room for 2,048 tokens.
                history(self, m, ids, want, np.random.default_rng(number), 2 if way[2] else 5)
                self.assertEqual(m.stats()['weights_held'] > 0, way[2] > 0 or synthetic.PACKED)

    def test_failures(self):
        path, ids = self.model(seed=9), tokens(9, 60)
        with zd.Model(path, 2) as m, m.session(50) as s:
            want = s.append(ids[:40])
            with self.assertRaises(zd.Error):
                s.append(ids[40:])  # there is no room for them
            with self.assertRaises(zd.Error):
                s.tree(ids[:2], [-1, -1])
            self.assertEqual(len(s), 40)
            s.rewind(39)
            self.assertTrue(same(s.append(ids[39:40]), want))

    def test_prefer(self):
        prefers(self, self.model(seed=3, calm=True, experts=256, hidden=256), prompts=True)

    def test_server(self):
        crowd(self, self.model(seed=6, positions=4096, text=text(6)))


if __name__ == '__main__':
    unittest.main()
