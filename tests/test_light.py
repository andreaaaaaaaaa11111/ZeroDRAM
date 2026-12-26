"""Lighter copies: experts whose weights are rounded again, the files with them, and how these are made while the original comes
from the network, with interruptions."""
import ctypes as C
import hashlib
import http.server
import json
import os
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import hybrids
import synthetic
import test_server
import zerodram as zd
from test_engine import same, tokens
from test_program import PROGRAM
from test_source import UNIT, Shelf, outage
from zerodram.convert import FIRST, HEADER
from zerodram.core import library
from zerodram.large import MORE

STEPS = 1, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8
ENTRY = [('at', '<i8'), ('bytes', '<u4'), ('check', '<u4')]


class File:
    """The header and the experts of a weight file."""
    def __init__(self, path):
        self.b = b = Path(path).read_bytes()
        h, more = struct.unpack_from(HEADER, b), struct.unpack_from('<' + MORE, b, struct.calcsize(HEADER))
        self.kind, self.storage, self.layers, self.dim, self.hidden = h[2:7]
        self.bytes, self.each, self.far, self.table = h[11], more[1] + (self.kind > 2), more[3], more[8]
        self.entry = np.frombuffer(b, ENTRY, self.layers * self.each, self.table)
        self.place = self.entry['at'] & (1 << 43) - UNIT

    def expert(self, i):
        """As it is in memory."""
        a, n = int(self.place[i]), int(self.entry['bytes'][i])
        b = self.b[a:a + n]
        assert library().zd_checksum(b, n) == self.entry['check'][i]
        return tight(self, b, 0) if self.storage else b

    def shape(self):
        return self.dim, self.hidden, int(self.kind == 3)


def tight(f, b, pack):
    out = C.create_string_buffer(4 * len(b) + (1 << 20))
    n = library().zd_tight(*f.shape(), pack, b, len(b), out, len(out))
    assert n > 0
    return out.raw[:n]


def lighten(f, b, step, price=.5):
    out = C.create_string_buffer(len(b) + (1 << 20))
    n = library().zd_lighten(*f.shape(), step, price, b, len(b), out, len(out))
    return out.raw[:n] if n > 0 else None


def answers(path, ids, **k):
    with zd.Model(path, 2, **k) as m, m.session(300) as s:
        x = np.concatenate([np.ravel(s.append(ids[a:b])) for a, b in zip([0, *range(60, 90, 3)], range(60, 93, 3))])
        return x


class Light(unittest.TestCase):
    call, json, get = (classmethod(getattr(test_server.Server, k).__func__) for k in ('call', 'json', 'get'))
    ask = staticmethod(test_server.Server.ask)

    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.folder = folder = Path(cls.box.name)
        cls.shelf = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Shelf)
        cls.shelf.handle_error = lambda *a: None
        threading.Thread(target=cls.shelf.serve_forever, daemon=True).start()
        text = synthetic.tokenizer(np.random.default_rng(3), modern=True)[0]
        cls.source = dict(large=synthetic.large(folder / 'large', seed=2, dim=256, hidden=512, experts=96, layers=3, head=64, heads=4, calm=True, text=text),
                          deep=synthetic.deep(folder / 'deep', seed=3, dim=256, hidden=1024, ratios=(0, 4), positions=320, calm=True),
                          hybrid=hybrids.hybrid(folder / 'hybrid', seed=4, dim=256, hidden=1024, looks=(0, 1), positions=320, calm=True))
        offers = []
        for name in cls.source:
            content = (folder / name).read_bytes()
            Shelf.files[name] = content
            offers.append(dict(id=name, file=name + '.zdram', name=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest(),
                               experts=1, url=f'http://127.0.0.1:{cls.shelf.server_port}/{name}'))
        (folder / 'list.json').write_text(json.dumps(dict(models=offers)))

    @classmethod
    def tearDownClass(cls):
        cls.shelf.shutdown()
        cls.shelf.server_close()
        cls.box.cleanup()

    def setUp(self):
        Shelf.asked, Shelf.way, Shelf.delay, Shelf.spoil = [], '', 0, set()
        box = tempfile.TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.models = Path(box.name)
        self.env = dict(os.environ, ZERODRAM_MODELS=str(self.folder / 'list.json'), ZERODRAM_FOLDER=str(self.models))

    def program(self, *words, good=True):
        r = subprocess.run([PROGRAM, *map(str, words)], capture_output=True, text=True, env=self.env, timeout=100)
        self.assertEqual(r.returncode == 0, good, r.stderr)
        return r

    def size(self, name, share):
        """Bytes of a copy whose experts have this share of their size, in MB."""
        f = File(self.folder / name)
        own = f.entry['bytes'].sum()
        return (len(f.b) - own + share * own) / 1e6

    def test_numbers(self):
        """Every step makes an expert smaller, and the weights change by about as much as they should."""
        for name in self.source:
            f = File(self.folder / name)
            for i in 0, f.each + 1:
                b = f.expert(i)
                sizes = [len(lighten(f, b, s)) for s in STEPS]
                self.assertEqual(sizes, sorted(sizes, reverse=True))
                self.assertLess(sizes[-1], .8 * len(b))
                self.assertIsNone(lighten(f, b, .5))
                self.assertIsNone(lighten(f, b, 17))
                self.assertIsNone(lighten(f, b[:100], 2))

    def check(self, name, path, whole=False):
        """A copy has the same bytes as the original, except for lighter experts. Returns how many of these it has."""
        a, b, lighter = File(self.folder / name), File(path), 0
        self.assertEqual(len(b.b), b.bytes)
        self.assertEqual((a.kind, a.layers, a.dim, a.hidden, a.far, a.table), (b.kind, b.layers, b.dim, b.hidden, b.far, b.table))
        size = a.entry.nbytes
        self.assertEqual(a.b[FIRST:a.table], b.b[FIRST:b.table])
        self.assertEqual(a.b[a.table + size:a.place.min()], b.b[b.table + size:b.place.min()])
        self.assertEqual(b.storage, a.storage or a.kind == 3)
        for i in range(len(a.entry)):
            x, y = a.expert(i), b.expert(i)
            self.assertEqual(int(a.entry['at'][i]) % UNIT, int(b.entry['at'][i]) % UNIT)
            if x == y:
                continue
            lighter += 1
            self.assertFalse(a.kind > 2 and i % a.each == a.each - 1, 'the expert of all tokens')
            self.assertIn(y, [lighten(a, x, s) for s in STEPS[1:]])
        if a.kind == 4:
            gram = [struct.unpack_from('<q', f.b, struct.calcsize(HEADER + MORE) + struct.calcsize('<q2Q5i2i5i'))[0] for f in (a, b)]
            self.assertEqual(a.b[gram[0]:], b.b[gram[1]:])
        return lighter

    def test_file(self):
        """A copy of a file: a whole model of the size that was asked for, whose answers are close to those of the original."""
        for name in self.source:
            with self.subTest(name):
                far = []
                ids = tokens(5, 92)
                want = answers(self.folder / name, ids)
                for share in .85, .55:
                    path, size = self.models / f'{name}{share}.zdram', self.size(name, share)
                    self.program('light', self.folder / name, path, '--size', size)
                    self.assertGreater(self.check(name, path), 3)
                    self.assertLess(abs(path.stat().st_size / 1e6 / size - 1), .25)  # these experts are not like real ones
                    self.assertFalse(Path(f'{path}.light').exists())
                    got = answers(path, ids)
                    same(answers(path, ids, memory=int(4e8)), got)
                    far.append(np.linalg.norm(got - want) / np.linalg.norm(want))
                self.assertTrue(0 < far[0] < far[1] < 1.5, far)
                r = self.program('light', self.folder / name, self.models / 'x', '--size', .01, good=False)
                self.assertIn('cannot be that small', r.stderr)
                r = self.program('light', path, self.models / 'y', '--size', size, good=False)
                self.assertIn('lighter copy already', r.stderr)

    def test_network(self):
        """The same file while the original comes from the network, also if the connection breaks, if something arrives damaged, and if
        a part of a download is here."""
        for name in self.source:
            size = self.size(name, .7)
            self.program('light', self.folder / name, self.models / 'want', '--size', size)
            want = (self.models / 'want').read_bytes()
            path = self.models / f'{name}.zdram'
            f = File(self.folder / name)
            for way in '', 'broken', 'busy', 'spoilt', 'part':
                with self.subTest(name, way=way):
                    Shelf.way, Shelf.asked = way if way in ('broken', 'busy') else '', []
                    if way == 'spoilt':
                        Shelf.spoil = {int(f.place[3]) + 99}
                    if way == 'part':
                        subprocess.run([PROGRAM, 'get', name, '--disk', str(self.size(name, .8))], env=self.env, check=True, capture_output=True, timeout=60)
                        self.assertTrue(Path(f'{path}.part').exists())
                        Shelf.asked = []
                    self.program('get', name, '--light', size)
                    self.assertEqual(path.read_bytes(), want)
                    self.assertEqual([p.name for p in self.models.iterdir() if name in p.name], [path.name])
                    asked = sum(b - a for a, b in Shelf.asked)
                    if way == 'part':
                        self.assertLess(asked, .5 * len(f.b))
                    elif not way:
                        self.assertLess(asked, 1.02 * len(f.b))
                    r = self.program('get')
                    self.assertIn('lighter copy', r.stdout)
                    path.unlink()

    def test_same_weights(self):
        """With enough room no weight changes: the experts are only packed, and the answers stay the same, bit for bit."""
        whole, ids = len(Shelf.files['deep']), tokens(1, 120)
        share = 1. if synthetic.PACKED else .97
        self.program('get', 'deep', '--light', share * whole / 1e6)
        path = self.models / 'deep.zdram'
        self.assertLessEqual(path.stat().st_size, share * whole)
        self.assertEqual(answers(path, ids).tobytes(), answers(self.folder / 'deep', ids).tobytes())

    def test_outage(self):
        size = self.size('large', .7)
        self.program('light', self.folder / 'large', self.models / 'want', '--size', size)
        outage(self, ['large', '--light', size])
        self.assertEqual((self.models / 'large.zdram').read_bytes(), (self.models / 'want').read_bytes())

    def test_damaged(self):
        """If what every pass needs has arrived damaged nothing is made of it, and the next time all is well."""
        size = self.size('large', .7)
        self.program('light', self.folder / 'large', self.models / 'want', '--size', size)
        Shelf.spoil = {FIRST + 999}
        r = self.program('get', 'large', '--light', size, good=False)
        self.assertIn('damaged', r.stderr)
        self.program('get', 'large', '--light', size)
        self.assertEqual((self.models / 'large.zdram').read_bytes(), (self.models / 'want').read_bytes())

    def test_interruptions(self):
        """The program ends in the middle, with and without a warning, and later goes on."""
        for name in self.source:
            size = self.size(name, .6)
            self.program('light', self.folder / name, self.models / 'want', '--size', size)
            path, times = self.models / f'{name}.zdram', 0
            for n in range(60):
                Shelf.delay = .004
                with subprocess.Popen([PROGRAM, 'get', name, '--light', str(size)], env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
                    try:
                        p.wait(.25 * 1.12**n)  # a busy computer gets more time
                    except subprocess.TimeoutExpired:
                        p.send_signal(signal.SIGKILL if n % 2 else signal.SIGINT)
                        times += 1
                    else:
                        self.assertEqual(p.returncode, 0, p.stderr.read().decode())
                    p.communicate()
                if path.exists():
                    break
            self.assertGreater(times, 1)
            self.assertEqual(path.read_bytes(), (self.models / 'want').read_bytes())
            self.assertFalse(Path(f'{path}.light').exists())

    def test_name(self):
        """The program ended between the last byte and the new name."""
        for name in self.source:
            size, path = self.size(name, .6), self.models / f'{name}.zdram'
            self.program('get', name, '--light', size)
            want = path.read_bytes()
            path.rename(f'{path}.light')
            Shelf.asked = []
            self.program('get', name, '--light', size)
            self.assertEqual(path.read_bytes(), want)
            self.assertEqual(Shelf.asked, [])

    def test_behind_the_experts(self):
        """The experts are there, but not the table behind them: later only this comes. A page of it arrives damaged."""
        size = self.size('hybrid', .7)
        self.program('light', self.folder / 'hybrid', self.models / 'want', '--size', size)
        path, want = self.models / 'hybrid.zdram', (self.models / 'want').read_bytes()
        gram = struct.unpack_from('<q', Shelf.files['hybrid'], struct.calcsize(HEADER + MORE) + struct.calcsize('<q2Q5i2i5i'))[0]
        for way in 'cut', 'spoilt':
            with self.subTest(way):
                Shelf.last, Shelf.way, Shelf.spoil = gram, way, {gram + 5000} if way == 'spoilt' else set()
                self.program('get', 'hybrid', '--light', size, good=way != 'cut')
                self.assertEqual(path.exists(), way != 'cut')
                if way == 'cut':
                    Shelf.way, Shelf.asked = '', []
                    self.program('get', 'hybrid', '--light', size)
                    self.assertGreaterEqual(min(Shelf.asked)[0], gram)
                self.assertEqual(path.read_bytes(), want)
                path.unlink()

    def test_wish(self):
        """Another wish begins the experts again, and what the user has done with the model counts."""
        size = self.size('large', .6)
        Shelf.delay = .004
        with subprocess.Popen([PROGRAM, 'get', 'large', '--light', str(size)], env=self.env, stderr=subprocess.PIPE) as p:
            time.sleep(.6)
            p.send_signal(signal.SIGINT)
            p.communicate()
        Shelf.delay = 0
        other = self.size('large', .9)
        self.program('get', 'large', '--light', other)
        self.program('light', self.folder / 'large', self.models / 'want', '--size', other)
        self.assertEqual((self.models / 'large.zdram').read_bytes(), (self.models / 'want').read_bytes())
        r = self.program('get', 'large', '--light', size, '--for', 'it,klingon', good=False)
        self.assertIn('klingon', r.stderr)

    def test_server(self):
        """Through the server: with nothing here, over a complete file and a part of one that are open, and wrong requests."""
        size = int(self.size('large', .7) * 1e6)
        self.program('light', self.folder / 'large', self.models / 'want', '--size', size / 1e6, '--for', 'it,math')
        want = (self.models / 'want').read_bytes()
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            Light.port = s.getsockname()[1]
        p = subprocess.Popen([PROGRAM, 'serve', '--port', str(self.port), '--threads', '2'], env=self.env, stderr=subprocess.PIPE)
        self.addCleanup(p.communicate)
        self.addCleanup(p.terminate)
        for _ in range(200):
            try:
                socket.create_connection(('127.0.0.1', self.port), 1).close()
                break
            except OSError:
                time.sleep(.05)
        path = self.models / 'large.zdram'

        def now():
            return next(m for m in self.get('/library')['models'] if m['id'] == 'large')

        def until(copy):
            for _ in range(600):
                if (m := now())['state'] == 'here' and ('copy' in m) == copy:
                    return m
                self.assertNotEqual(m['state'], 'failed', m)
                time.sleep(.02)
            self.fail(now())

        def opened():
            m = self.get('/engine')['model']
            return m and m['bytes']

        whole, wish = len(Shelf.files['large']), dict(light='large', bytes=size, kinds=['it', 'math'])
        self.json(wish, '/library')
        m = until(True)
        self.assertEqual((m['copy'], m['kinds'], m['bytes']), (len(want), ['it', 'math'], whole))
        self.assertEqual(path.read_bytes(), want)
        self.json(dict(model='large.zdram'), '/engine')
        self.assertEqual(opened(), len(want))
        self.json(self.ask('Hello', temperature=0, max_tokens=4))
        # A complete file stays open meanwhile.
        self.json(dict(remove='large.zdram'), '/library')
        self.json(dict(get='large'), '/library')
        until(False)
        self.json(dict(model='large.zdram'), '/engine')
        self.json(wish, '/library')
        self.assertEqual(opened(), whole)
        until(True)
        self.json(self.ask('Hello', temperature=0, max_tokens=4))
        self.json(dict(model='large.zdram'), '/engine')
        self.assertEqual(opened(), len(want))
        # What has arrived of a download is used up.
        self.json(dict(remove='large.zdram'), '/library')
        self.json(dict(get='large', disk=int(self.size('large', .8) * 1e6)), '/library')
        for _ in range(600):
            if (m := now())['state'] == 'part' and m['ready']:
                break
            time.sleep(.02)
        self.json(dict(model='large.zdram'), '/engine')
        self.assertEqual(opened(), whole)
        self.json(wish, '/library')
        self.assertIsNone(self.get('/engine')['model'])
        until(True)
        self.assertEqual(path.read_bytes(), want)
        self.assertEqual(sorted(f.name for f in self.models.iterdir()), ['large.zdram', 'want'])
        for body in dict(light='large'), dict(light='other', bytes=1000), dict(light='large', bytes=1000, kinds=['x']), dict(light=1, bytes=1000):
            self.assertEqual(self.call(body, '/library')[0], 400, body)


if __name__ == '__main__':
    unittest.main()
