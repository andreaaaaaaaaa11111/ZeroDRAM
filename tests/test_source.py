"""Models whose file is not, or not completely, on this computer. They have the same results while it arrives, with a limit for
the disk, over connections that break, and if parts arrive damaged."""
import hashlib
import http.server
import json
import os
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
from test_engine import largest_error, same, tokens
from test_program import PROGRAM

UNIT = 16384


def arrived(path):
    """What there is of a download: bytes, all bytes, limit."""
    size = path.stat().st_size
    with open(path, 'rb') as f:
        f.seek(size - UNIT)
        magic, total, limit = struct.unpack('<8s2q', f.read(24))
        assert magic == b'ZDPART01'
        f.seek(-(-total // UNIT) * UNIT)
        bits = np.frombuffer(f.read(size - UNIT - f.tell()), 'u1')
    return int(np.unpackbits(bits).sum()) * UNIT, total, limit


class Shelf(http.server.BaseHTTPRequestHandler):
    """Sends parts of files. way: what goes wrong."""
    protocol_version = 'HTTP/1.1'
    files, asked, way, delay, spoil, last = {}, [], '', 0, set(), 0

    def do_GET(self):
        content = self.files.get(self.path.strip('/'))
        if content is None:
            return self.send_error(404)
        if self.way == 'dead':
            self.close_connection = True
            return
        if self.way == 'gone':
            return self.send_error(404)
        if self.way == 'busy':
            Shelf.way = ''
            return self.send_error(503)
        a, b = 0, len(content) - 1
        if self.way != 'whole' and 'Range' in self.headers:
            a, b = (int(x) for x in self.headers['Range'][6:].split('-'))
            if self.way == 'cut' and a >= self.last:  # what lies there is missing
                return self.send_error(404)
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {a}-{b}/{len(content)}')
        else:
            self.send_response(200)
        self.asked.append((a, b + 1))
        body = bytearray(content[a:b + 1])
        for x in [x for x in list(self.spoil) if a <= x <= b]:
            body[x - a] ^= 1
            self.spoil.discard(x)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        if self.way == 'broken' and len(body) > 9999 and len(self.asked) % 3:
            body = body[:len(body) * 2 // 3]
            self.close_connection = True
        try:
            for i in range(0, len(body), 65536):
                if self.way == 'dead':
                    self.close_connection = True
                    return
                self.wfile.write(body[i:i + 65536])
                if self.delay:
                    time.sleep(self.delay)
        except OSError:
            pass

    def log_message(self, *a):
        pass


def outage(self, words, seconds=16):
    """`zerodram get` while the network is away for some time, after a third of the file."""
    Shelf.asked, Shelf.delay = [], .02
    size = len(Shelf.files[words[0]])
    p = subprocess.Popen([PROGRAM, 'get', *map(str, words)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=self.env)
    try:
        end = time.time() + 60
        while sum(b - a for a, b in list(Shelf.asked)) < size / 3 and p.poll() is None and time.time() < end:
            time.sleep(.01)
        Shelf.way, Shelf.delay = 'dead', 0
        time.sleep(seconds)
        going = p.poll() is None
        Shelf.way = ''
        words = p.communicate(timeout=60)[1]
    finally:
        p.kill()
    self.assertEqual((going, p.returncode), (True, 0), words)


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.folder = folder = Path(cls.box.name)
        cls.shelf = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Shelf)
        cls.shelf.handle_error = lambda *a: None
        threading.Thread(target=cls.shelf.serve_forever, daemon=True).start()
        text = synthetic.tokenizer(np.random.default_rng(3), modern=True)[0]
        cls.source = dict(large=synthetic.large(folder / 'large', seed=2, experts=96, top=4, layers=4, share=.1, calm=True, text=text),
                          deep=synthetic.deep(folder / 'deep', seed=3, calm=True), hybrid=hybrids.hybrid(folder / 'hybrid', seed=4, calm=True))
        offers = []
        for name in 'large', 'deep', 'hybrid':
            content = (folder / name).read_bytes()
            Shelf.files[name] = content
            offers.append(dict(id=name, file=name + '.zdram', name=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest(),
                               url=f'http://127.0.0.1:{cls.shelf.server_port}/{name}'))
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

    def bring(self, *words):
        return subprocess.run([PROGRAM, 'get', *map(str, words)], capture_output=True, text=True, env=self.env, timeout=60)

    def some(self, name, share):
        """A part of a model. share: of its file, may be on the disk."""
        size = len(Shelf.files[name])
        r = self.bring(name, '--disk', size * share / 1e6)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, f'{self.models}/{name}.zdram'), r.stderr)
        self.assertIn('comes from the network', r.stderr)
        part = self.models / f'{name}.zdram.part'
        self.assertFalse((self.models / f'{name}.zdram').exists())
        here, total, limit = arrived(part)
        self.assertEqual(total, size)
        self.assertLessEqual(here, limit)
        self.assertGreater(here, limit * .8)
        return self.models / f'{name}.zdram', part, limit

    def states(self, path, ids, memory=0, threads=3):
        """Long and short passes of two conversations."""
        with zd.Model(path, threads, 0, memory) as m:
            a, b = m.session(300), m.session(300)
            first = [a.append(ids[:90]), b.append(ids[90:190]), a.append(ids[190:191])]
            both = zd.run([(a, ids[191:193]), (b, ids[193:200])])
            return np.concatenate([first, *both, [b.append([t]) for t in ids[200:215]]])

    def test_little_disk(self):
        ids = tokens(1, 215)
        for name, share in ('large', .6), ('deep', .75), ('hybrid', .9):
            path, part, limit = self.some(name, share)
            Shelf.asked.clear()
            want = self.states(self.folder / name, ids)
            for memory in 0, 1:
                self.assertTrue(same(self.states(path, ids, memory), want), (name, memory))
                self.assertLessEqual(arrived(part)[0], limit)
                self.assertLessEqual(part.stat().st_blocks * 512, limit + (4 << 20))
            self.assertTrue(Shelf.asked)
            data = Shelf.files[name]
            with open(part, 'rb') as f:  # what is there is right
                self.assertEqual(f.read(4096), data[:4096])

    def test_shrink(self):
        """A complete file gives a part of the disk back, the experts that this computer uses least."""
        ids, usual = tokens(1, 215), tokens(9, 5)
        for name, share in ('large', .6), ('deep', .75), ('hybrid', .9):
            path, part, size = self.models / f'{name}.zdram', self.models / f'{name}.zdram.part', len(Shelf.files[name])
            for learn in False, True:
                self.assertEqual(self.bring(name).returncode, 0)
                want = self.states(path, ids)
                for _ in range(2):  # it goes on from what is known
                    with zd.Model(path, 2, zd.LEARN if learn else 0, 1) as m:
                        for _ in range(300):
                            m.session(9).append(usual)
                self.assertEqual((self.models / f'{name}.zdram.uses').exists(), learn)
                r = self.bring(name, '--disk', size * .01 / 1e6)
                self.assertEqual((r.returncode, 'too small' in r.stderr, path.exists()), (1, True, True), r.stderr)
                Shelf.asked.clear()
                r = self.bring(name, '--disk', size * share / 1e6)
                self.assertEqual((r.returncode, path.exists()), (0, False), r.stderr)
                here, total, limit = arrived(part)
                self.assertEqual((total, limit), (size, int(size * share)))
                self.assertTrue(limit * .8 < here <= limit, (here, limit))
                self.assertLessEqual(part.stat().st_blocks * 512, limit + (4 << 20))
                with zd.Model(path, 2, 0, 1) as m:
                    m.session(9).append(usual)
                if learn:  # what is usual here has stayed. A wrong forecast may still ask for others
                    self.assertAlmostEqual(np.fromfile(f'{path}.uses', '<f8', 1, offset=24)[0], 3000, delta=99)
                    uses = np.fromfile(f'{path}.uses', '<f4', offset=32)
                    self.assertGreater((uses > 500).sum(), 9)
                    places = self.table(name)[0][:, 0]
                    self.assertFalse(set(places[uses > 0]) & {a for a, _ in Shelf.asked}, name)
                self.assertTrue(same(self.states(path, ids, 1), want), name)
                self.assertTrue(Shelf.asked)
            self.assertEqual(self.bring(name).returncode, 0)  # and back
            self.assertEqual(path.read_bytes(), Shelf.files[name])
        # The computer has stopped in the middle of it.
        size = len(Shelf.files['large'])
        for more in b'', bytes(9999):
            (self.models / 'large.zdram').write_bytes(Shelf.files['large'] + more)
            self.assertIn('on this computer', self.bring().stdout)
            self.assertEqual((self.models / 'large.zdram').stat().st_size, size)
        self.assertEqual(self.bring('large', '--disk', size * .7 / 1e6).returncode, 0)
        os.rename(self.models / 'large.zdram.part', self.models / 'large.zdram')
        self.bring()
        self.assertTrue((self.models / 'large.zdram.part').exists())

    def test_uses(self):
        """The file with the uses: with and without a limit for the memory, from several models at once, or damaged."""
        path, ids = self.models / 'a.zdram', tokens(3, 60)
        os.link(self.folder / 'large', path)
        uses = self.models / 'a.zdram.uses'
        count = lambda: np.fromfile(uses, '<f4', offset=32).sum()
        known = lambda: np.fromfile(uses, '<f8', 1, offset=24)[0]
        with zd.Model(path, 2, zd.LEARN) as a, zd.Model(path, 2, zd.LEARN, 1) as b:
            want = a.session(99).append(ids)
            self.assertTrue(same(b.session(99).append(ids), want))
        self.assertAlmostEqual(known(), 120, delta=1)
        self.assertTrue(60 * 4 < count() <= 120 * 4 * 4)
        good = uses.read_bytes()
        for bad in b'', good[:-1], b'X' + good[1:], good[:32] + b'\xff' * (len(good) - 32):
            uses.write_bytes(bad)
            with zd.Model(path, 2, zd.LEARN, 1) as m:
                self.assertTrue(same(m.session(99).append(ids), want))
            self.assertEqual((known(), len(uses.read_bytes())), (60, len(good)))

    def test_local(self):
        """Without the network the best ones of the experts that are there are asked, and nothing else changes."""
        ids = tokens(5, 120)
        for name, share, kind in (('large', .5, synthetic.LargeReference), ('deep', .7, synthetic.DeepReference),
                                  ('hybrid', .75, hybrids.HybridReference)):
            path, part, _ = self.some(name, share)
            here, (experts, _) = self.bits(part), self.table(name)
            gone = np.array([not here[a // UNIT:-(-(a + n) // UNIT)].all() for a, n in experts])
            self.assertGreater(gone.mean(), .1)
            source = self.source[name]
            reference = kind(source)
            count = source['count'] if 'count' in source else 96
            reference.gone = gone.reshape(len(source['layers']), -1)[:, :count]
            want, got = reference.run(ids), []
            Shelf.asked.clear()
            for flags, threads, memory in (0, 3, 0), (zd.NEON, 1, 1), (zd.SCALAR | zd.DISK, 2, 1):
                with zd.Model(path, threads, flags | zd.LOCAL, memory) as m, m.session(300) as s:
                    got.append(np.concatenate([zd.run([(s, x)])[0] for x in (ids[:70], ids[70:])]))
            self.assertFalse(Shelf.asked)
            self.assertTrue(same(*got), name)
            with zd.Model(self.folder / name) as m, m.session(300) as s:
                whole = zd.run([(s, ids)])[0]
            error, change = (np.median(largest_error(got[0], x)) for x in (want, whole))
            self.assertLess(error, .06, name)
            self.assertGreater(change, 5 * error, name)

    def test_outage(self):
        """The network is away for longer than a program waits that has not got anything yet."""
        outage(self, ['large'])
        self.assertEqual((self.models / 'large.zdram').read_bytes(), Shelf.files['large'])

    def test_network(self):
        texts = [tokens(2 + i, n) for i, n in enumerate((60, 25, 80, 80))]
        path, part, _ = self.some('large', .55)
        with zd.Model(self.folder / 'large', 3) as m:
            want = [m.session(100).append(t) for t in texts]
        with zd.Model(path, 3, 0, 1) as m:
            Shelf.way = 'dead'
            with self.assertRaisesRegex(Exception, 'network'):
                m.session(100).append(texts[0])
            Shelf.way = 'broken'
            self.assertTrue(same(m.session(100).append(texts[0]), want[0]))
            Shelf.way = 'busy'
            self.assertTrue(same(m.session(100).append(texts[1]), want[1]))
        # It goes and comes back. A reader that notices late that it has gone must not stop the answer after that.
        with zd.Model(path, 3, 0, 1) as m:
            for i in range(12):
                x = tokens(100 + i, 40)
                Shelf.way = 'gone'
                with self.assertRaisesRegex(Exception, 'network'):
                    m.session(60).append(x)
                Shelf.way = ''
                m.session(60).append(x)
        # Every expert arrives damaged the first time.
        experts, _ = self.table('large')
        here = self.bits(part)
        places = {int(p) for p in experts[:, 0] if not here[p // UNIT]}
        Shelf.spoil, Shelf.asked = {p + 100 for p in places}, []
        with zd.Model(path, 3, 0, 1) as m:
            self.assertTrue(same([m.session(100).append(t) for t in texts[2:]], want[2:]))
        starts = [a for a, _ in Shelf.asked]
        self.assertGreater(len(places) - len(Shelf.spoil), 20)
        self.assertGreater(sum(starts.count(p) > 1 for p in places), 20)

    def table(self, name):
        """Places and sizes of the experts."""
        data = Shelf.files[name]
        layers, = struct.unpack_from('<q', data, 32)
        experts, _, _ = struct.unpack_from('<3q', data, 256)
        at, = struct.unpack_from('<q', data, 304)
        x = np.frombuffer(data, '<i8,<u4,<u4', int(layers * (experts + (name != 'large'))), at)  # one more that all tokens use
        return np.stack([x['f0'] & (1 << 43) - UNIT, x['f1']], 1), len(data)

    def bits(self, part):
        size, (_, total, _) = part.stat().st_size, arrived(part)
        with open(part, 'rb') as f:
            f.seek(-(-total // UNIT) * UNIT)
            return np.unpackbits(np.frombuffer(f.read(size - UNIT - f.tell()), 'u1'), bitorder='little')

    def test_damage(self):
        """What is wrong on the disk comes again, and nothing else."""
        path, part, _ = self.some('large', .7)
        here, (experts, size) = self.bits(part), self.table('large')
        there = [i for i in range(len(experts)) if here[experts[i, 0] // UNIT]]
        places = [int(experts[there[7], 0]) + 9, int(experts[there[20], 0]) + 500]
        for wrong in places, [70000]:  # two experts, the table of the tokens
            data = Shelf.files['large']
            self.assertTrue(all(here[x // UNIT] for x in wrong))
            with open(part, 'r+b') as f:
                for x in wrong:
                    f.seek(x)
                    f.write(bytes([data[x] ^ 4]))
            Shelf.asked.clear()
            self.assertEqual(self.bring('large').returncode, 0)
            self.assertEqual(path.read_bytes(), data)
            twice = [x for x in wrong if any(a <= x < b for a, b in Shelf.asked)]
            self.assertEqual(twice, wrong)
            self.assertLess(sum(b - a for a, b in Shelf.asked), size * .6)
            path.unlink()
            self.some('large', .7)
            here = self.bits(part)

    def test_while_it_arrives(self):
        server = test_server.Server
        old = os.environ.copy()
        os.environ.update(self.env)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old)))
        Shelf.delay = .02
        server.model = str(self.models)
        process = server.start()
        try:
            card = lambda: next(x for x in server.get('/library')['models'] if x['id'] == 'large')
            self.assertEqual((card()['state'], card()['ready']), ('none', False))
            server.json(dict(get='large'), path='/library')
            while not card()['ready']:
                time.sleep(.01)
            self.assertEqual(card()['state'], 'loading')
            self.assertIn('large.zdram', str(server.get('/engine/models')))
            server.json(dict(model='large.zdram'), path='/engine')
            while server.get('/engine')['opening']:
                time.sleep(.01)
            self.assertEqual(card()['state'], 'loading')
            ask = [server.ask(q, temperature=0) for q in ('Hello', 'What is this?', 'Tell me more. ' * 9)]
            early = [server.answer(a) for a in ask]
            Shelf.delay = 0
            while card()['state'] != 'here':
                self.assertNotEqual(card()['state'], 'failed', card())
                time.sleep(.02)
            self.assertEqual([server.answer(a) for a in ask], early)
        finally:
            process.terminate()
            process.communicate(timeout=20)
        self.assertEqual((self.models / 'large.zdram').read_bytes(), Shelf.files['large'])
        self.assertFalse((self.models / 'large.zdram.part').exists())
        server.model = str(self.models / 'large.zdram')
        process = server.start()
        try:
            self.assertEqual([server.answer(a) for a in ask], early)
            # The open model gives a part of the disk back, and takes it again.
            size = len(Shelf.files['large'])
            for share, state in (.7, 'part'), (.6, 'part'), (0, 'here'):
                server.json(dict(get='large', disk=int(size * share)), path='/library')
                while card()['state'] == 'loading' or card()['state'] == 'checking':
                    time.sleep(.01)
                now = card()
                self.assertEqual((now['state'], now['ready'], now['limit']), (state, True, int(size * share)), now)
                self.assertTrue(now['done'] <= size * (share or 1))
                self.assertEqual(server.get('/engine')['model']['file'], 'large.zdram')
                self.assertEqual([server.answer(a) for a in ask], early)
        finally:
            process.terminate()
            process.communicate(timeout=20)

    def test_problems(self):
        size = len(Shelf.files['large'])
        r = self.bring('large', '--disk', size * .01 / 1e6)
        self.assertEqual(r.returncode, 1)
        self.assertIn('too small', r.stderr)
        r = subprocess.run([PROGRAM, 'run', 'large', 'Hello'], capture_output=True, text=True, env=self.env, timeout=60)
        self.assertIn('zerodram get large', r.stderr)
        Shelf.way = 'whole'  # a server that does not know parts
        r = self.bring('deep')
        self.assertEqual(r.returncode, 1)
        self.assertIn('parts of a file', r.stderr)
        Shelf.way = ''
        # The limit may change, and then there is none.
        path, part, _ = self.some('large', .5)
        few = arrived(part)[0]
        self.assertGreater(arrived(self.some('large', .7)[1])[0], few)
        r = subprocess.run([PROGRAM, 'run', 'large', 'Hello', '--temperature', '0', '--max-tokens', '9'], capture_output=True, text=True,
                           env=self.env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('comes from the network', r.stderr)
        self.assertEqual(self.bring('large').returncode, 0)
        self.assertEqual(path.read_bytes(), Shelf.files['large'])
        self.assertFalse(part.exists())


if __name__ == '__main__':
    unittest.main()
