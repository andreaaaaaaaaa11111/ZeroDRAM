"""Hybrid models (files of kind 4): recurrences, an attention with an index, gates for the branches, n-grams."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import hybrids
import synthetic
import test_server
import zerodram as zd
from test_deep import crowd, history, numbers, text
from test_engine import WAYS, largest_error, opened, prefers, same, tokens
from zerodram.large import expert, gated


class Hybrid(unittest.TestCase):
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
            self.models[key] = path, hybrids.hybrid(path, **shape)
        path, self.source = self.models[key]
        return path

    def test_against_numpy(self):
        """With a single layer most tokens agree closely. In the others an input is rounded to the other side."""
        for seed, (shape, most, close) in enumerate((
                (dict(looks=(0,), grams=0, twins=3), 1e-5, .6), (dict(looks=(1,), grams=0, heads=4, kv=2, head=64), 1e-5, .6),
                (dict(looks=(0,), place=0, code=(5, 4, 11), dim=160), 1e-5, .6), (dict(looks=(1,), place=0, head=256), 1e-5, .6),
                (dict(), .02, 0))):
            path, ids = self.model(seed=seed, share=.2, calm=True, **shape), tokens(seed, 200)
            want = hybrids.HybridReference(self.source).run(ids)
            with self.subTest(shape=shape), zd.Model(path, 2) as m, m.session(300) as s:
                h = np.concatenate([zd.run([(s, x)])[0] for x in (ids[:110], ids[110:])])
                error = largest_error(h, want)
                self.assertLess(np.median(error), most)
                self.assertGreaterEqual(np.mean(error < 1e-4), close)
                numbers(self, m, self.source, 8, self.source['hybrid']['last'][:2])

    def test_small_scales(self):
        """See the test of the same name in test_files.py."""
        path = Path(self.folder.name) / 'small.zdram'
        m, rng = hybrids.hybrid(path, 5), np.random.default_rng(0)
        want, smaller = path.read_bytes(), lambda: 2.**-rng.integers(15, 30)

        def shrink(matrix, f):
            w, kind, scale, bias = matrix
            return w, kind, scale.astype('d') / f, bias

        experts, each, end = iter(m['experts']), [], m['hybrid']['last']
        for l in m['layers']:
            for i, j in (0, 1), (2, 3), (4, 5), (8, 4), (6, 7):
                f = smaller()
                l['half'][i:i + 2] = (x.astype('d') * f for x in l['half'][i:i + 2])
                l['m'][j] = shrink(l['m'][j], f)
            for _ in range(m['count'] + 1):
                (gate, down, mean), u = next(experts), smaller()
                each.append(expert(gated(u, shrink(gate, f)), shrink(down, u), mean * u))
        f = smaller()
        end[:] = shrink(end[0], f), end[1], *(x.astype('d') * f for x in end[2:])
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

    def test_cuts_in_a_row(self):
        """The inputs of the last tokens are kept for five of them, however they are taken back."""
        ids = tokens(4, 72)
        with zd.Model(self.model(), 2) as m, m.session(100) as a, m.session(100) as b:
            want = zd.run([(a, ids)])[0]
            for n in (55, 62, 63, 64, 65, 68, 72):  # 64: a state is complete
                for cuts in (1, 5), (4, 2), (2, 3), (3, 3), (5, 5), (1, 1, 1, 1, 1, 1), (2, -1, 4), (5, -2, 3):
                    b.rewind(0)
                    b.append(ids[:n])
                    at = n
                    for c in cuts:  # negative: so many are added
                        if c < 0:
                            self.assertTrue(same(b.append(ids[at:at - c]), want[at - c - 1]), (n, cuts))
                        else:
                            b.rewind(at - c)
                        at -= c
                    self.assertTrue(same(zd.run([(b, ids[at:])])[0], want[at:]), (n, cuts))

    def test_prompts_keep_a_state(self):
        """The end of a prompt can change without computing its beginning again, also if its last pass is short."""
        path, ids = self.model(seed=9, positions=2048), tokens(9, 700)
        for memory in 0, 1:
            with zd.Model(path, 2, 0, memory) as m, m.session(700) as s:
                work = lambda: m.stats()['experts']
                each = (work(), s.append(ids[:32]), work())
                each = (each[2] - each[0]) / 32
                for n in 129, 260, 387, 641:
                    s.rewind(0)
                    s.append(ids[:n])
                    s.rewind(n - 9)
                    before, h = work(), s.append(ids[n - 9:n])
                    self.assertLess(work() - before, 45 * each)
                    s.rewind(0)
                    self.assertTrue(same(h, s.append(ids[:n])))

    def test_damaged(self):
        """The table of n-grams is checked when it is read."""
        path = self.model(seed=9, positions=2048)
        data, bad = bytearray(path.read_bytes()), Path(self.folder.name) / 'bad.zdram'
        g = self.source['hybrid']['grams']
        row = g['rows'](0, 1).tobytes()
        at = data.rindex(row)
        for i in range(0, 4096, 6):  # all rows of the first page
            data[at + i] ^= 1
        bad.write_bytes(data)
        for memory in 0, 1:
            with zd.Model(bad, 2, 0, memory) as m, m.session(300) as s, self.assertRaisesRegex(zd.Error, 'damaged'):
                s.append(tokens(9, 300))
            with zd.Model(path, 2, 0, memory) as m, m.session(50) as s:
                h = s.append(tokens(9, 40))
                with self.assertRaises(zd.Error):
                    s.append(tokens(9, 60)[40:])  # there is no room for them
                s.rewind(39)
                self.assertTrue(same(s.append(tokens(9, 40)[39:]), h))

    def test_prefer(self):
        prefers(self, self.model(seed=3, calm=True, experts=256, hidden=256))

    def test_server(self):
        crowd(self, self.model(seed=6, positions=4096, text=text(6)))

    def test_where_a_text_goes_on(self):
        """Many texts begin alike. The conversation that can go back there is used, not the one that has most in common."""
        path, Server = self.model(seed=6, positions=4096, text=text(6)), test_server.Server
        with zd.Model(path, 1) as m:
            one = len(m.encode('Tell me more. '))
        begin, more, long = ('Tell me more. ' * (n // one) for n in (600, 100, 500))
        Server.model = str(path)
        process = Server.start()
        try:
            def ask(end, **k):
                r = Server.json(dict(prompt=begin + end, max_tokens=5, temperature=0, **k), '/v1/completions')
                return r['choices'][0]['text'], r['usage']['prompt_tokens'], r['usage']['prompt_tokens_details']['cached_tokens']
            length = ask('')[1]
            for i in 1, 2:
                ask('?' + long * i)  # after that, this one has only the states of its last two ends
            self.assertEqual(ask('?' + more * 2 + '!')[2], 0)
            self.assertEqual(ask('')[2], 0)
            got, _, cached = ask('?' + more + '.')
            self.assertGreater(cached, length - 64)
            self.assertLessEqual(cached, length)
            self.assertEqual(ask('?' + more + '.', user='new')[::2], (got, 0))
        finally:
            process.terminate()
            process.communicate(timeout=20)

    def test_memory_decides_the_length(self):
        """These conversations are never in a temporary file. The server says how long one can be, and that much does fit."""
        path, Server = self.model(seed=6, positions=32768, text=text(6)), test_server.Server
        with zd.Model(path, 1) as m:
            one = len(m.encode('Tell me more. ' * 9)) - len(m.encode('Tell me more. ' * 8))
        Server.model, lengths = str(path), []
        for more in None, 0, 2, 4:
            process = Server.start(*[] if more is None else ['--memory', f'{least + more:.3f}'])
            try:
                now = Server.json(None, '/engine', 'GET')['settings']
                self.assertEqual(now['context'], now['longest'])
                least = now['least'] / 1e6 + .001
                lengths.append(now['longest'])
                many = now['longest'] // one
                self.assertEqual(Server.call(dict(prompt='Tell me more. ' * (many + 1), max_tokens=1), '/v1/completions')[0], 400)
                if more is None:
                    continue
                for i in 3, 2:  # with the states of two ends
                    usage = Server.json(dict(prompt='Tell me more. ' * (many - i), max_tokens=9999, temperature=0), '/v1/completions')['usage']
                    self.assertGreater(usage['total_tokens'], (many - i) * one)
                    self.assertLessEqual(usage['total_tokens'], now['longest'])
            finally:
                process.terminate()
                process.communicate(timeout=20)
        self.assertTrue(lengths[0] == 32768 or synthetic.PACKED)  # packed experts always have a limit
        self.assertGreaterEqual(lengths[1], 8192)
        self.assertEqual(sorted(lengths[1:]), lengths[1:])
        self.assertLess(lengths[2], 32768)


if __name__ == '__main__':
    unittest.main()
