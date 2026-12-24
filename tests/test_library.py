"""Models that are downloaded: whole, stopped and continued, over bad connections, wrong files. The same through the server,
which then opens the model and deletes it again."""
import hashlib
import http.server
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import test_server
from test_program import PROGRAM, write_model
from test_source import arrived


class Shelf(http.server.BaseHTTPRequestHandler):
    """Sends the file. The address says what goes wrong."""
    protocol_version = 'HTTP/1.1'
    content, asked = b'', []

    def do_GET(self):
        way, start = self.path.strip('/'), 0
        if way == 'moved':
            self.send_response(302)
            self.send_header('Location', '/good')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if way == 'missing':
            self.send_error(404)
            return
        if 'Range' in self.headers and way != 'whole':
            start, end = (int(x) for x in self.headers['Range'][6:].split('-'))
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(self.content)}')
        else:
            end = len(self.content) - 1
            self.send_response(200)
        self.asked.append((way, start))
        body = self.content[start:end + 1]
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            if way == 'broken' and len(self.asked) < 4:  # hangs up after a third
                self.wfile.write(body[:len(body) // 3])
                self.close_connection = True
            elif way == 'slow':
                for i in range(0, len(body), len(self.content) // 50):
                    self.wfile.write(body[i:i + len(self.content) // 50])
                    time.sleep(.02)
            else:
                self.wfile.write(body if way != 'wrong' or not start else body[:-1] + bytes([body[-1] ^ 1]))
        except OSError:
            pass

    def log_message(self, *a):
        pass


class Library(unittest.TestCase):
    call, json, get = (classmethod(getattr(test_server.Server, k).__func__) for k in ('call', 'json', 'get'))
    ask = staticmethod(test_server.Server.ask)

    def setUp(self):
        self.box = tempfile.TemporaryDirectory()
        self.addCleanup(self.box.cleanup)
        folder = Path(self.box.name)
        Shelf.content, Shelf.asked = Path(write_model(folder / 'x.zdram')).read_bytes(), []
        shelf = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Shelf)
        shelf.handle_error = lambda *a: None  # interrupted downloads
        threading.Thread(target=shelf.serve_forever, daemon=True).start()
        self.addCleanup(shelf.server_close)
        self.addCleanup(shelf.shutdown)
        ways = 'good moved missing broken slow whole wrong'.split()
        (folder / 'list.json').write_text(json.dumps(dict(models=[
            dict(id=w, file=w + '.zdram', name=w.title(), bytes=len(Shelf.content), sha256=hashlib.sha256(Shelf.content).hexdigest(),
                 url=f'http://127.0.0.1:{shelf.server_port}/{w}', en='"quoted"') for w in ways])))
        self.models = folder / 'some' / 'folder'
        self.env = dict(os.environ, ZERODRAM_MODELS=str(folder / 'list.json'), ZERODRAM_FOLDER=str(self.models))

    def run_get(self, *words, **k):
        return subprocess.run([PROGRAM, 'get', *words], capture_output=True, text=True, env=self.env, timeout=60, **k)

    def part(self, way):
        return self.models / (way + '.zdram.part')

    def begin(self, way):
        """Interrupts a download in the middle. How much has arrived."""
        p = subprocess.Popen([PROGRAM, 'get', way], env=self.env, stderr=subprocess.PIPE)
        while not self.part(way).exists() or self.part(way).stat().st_size < len(Shelf.content) or arrived(self.part(way))[0] < 40000:
            time.sleep(.01)
        p.terminate()
        self.assertIn(b'goes on from here', p.communicate(timeout=20)[1])
        self.assertEqual(p.returncode, 130)
        return arrived(self.part(way))[0]

    def test_whole(self):
        for way in 'good', 'moved', 'broken':
            Shelf.asked.clear()
            r = self.run_get(way)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, f'{self.models}/{way}.zdram'), r.stderr)
            self.assertEqual((self.models / (way + '.zdram')).read_bytes(), Shelf.content)
            self.assertFalse(self.part(way).exists())
        self.assertEqual(len(Shelf.asked), 4 + 1)  # it went on after every interruption
        self.assertEqual(len({start for _, start in Shelf.asked}), 4 + 1)
        # Nothing to do the second time. The name is as good as the path.
        Shelf.asked.clear()
        self.assertEqual(self.run_get('good').returncode, 0)
        self.assertFalse(Shelf.asked)
        r = subprocess.run([PROGRAM, 'info', 'good'], capture_output=True, text=True, env=self.env)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_continued(self):
        size = self.begin('slow')
        self.assertLess(size, len(Shelf.content))
        self.assertIn('begun', self.run_get().stdout)
        Shelf.asked.clear()
        self.assertEqual(self.run_get('slow').returncode, 0)
        self.assertEqual(Shelf.asked[0], ('slow', size))
        self.assertEqual((self.models / 'slow.zdram').read_bytes(), Shelf.content)
        # A server that always sends everything
        r = self.run_get('whole')
        self.assertEqual(r.returncode, 1)
        self.assertIn('parts of a file', r.stderr)
        # Damage in what has arrived before is found at the end, and the next try begins again. At its very beginning it is
        # found at once.
        for at, code in (20000, 1), (0, 0):
            (self.models / 'slow.zdram').unlink()
            self.begin('slow')
            with open(self.part('slow'), 'r+b') as f:
                f.seek(at)
                f.write(b'?' * 40)
            r = self.run_get('slow')
            self.assertEqual(r.returncode, code, r.stderr)
            if code:
                self.assertIn('checksum', r.stderr)
                self.assertEqual(self.run_get('slow').returncode, 0)
            self.assertEqual((self.models / 'slow.zdram').read_bytes(), Shelf.content)

    def test_problems(self):
        r = self.run_get('wrong')
        self.assertEqual(r.returncode, 1)
        self.assertIn('checksum', r.stderr)
        self.assertFalse(list(self.models.iterdir()))
        r = self.run_get('missing')
        self.assertEqual(r.returncode, 1)
        self.assertIn('404', r.stderr)
        self.assertIn('there is no model', self.run_get('other').stderr)
        r = subprocess.run([PROGRAM, 'run', 'good', 'Hello'], capture_output=True, text=True, env=self.env)
        self.assertIn('zerodram get good', r.stderr)
        # Not over an open connection, and nothing outside the folder
        for change in dict(url='http://example.org/x'), dict(url='file:///etc/hosts'), dict(file='../x.zdram'), dict(file='x.txt'), dict(sha256='0'), dict(bytes=0):
            other = dict(json.loads(Path(self.env['ZERODRAM_MODELS']).read_text())['models'][0], **change)
            path = Path(self.box.name) / 'other.json'
            path.write_text(json.dumps(dict(models=[other])))
            r = subprocess.run([PROGRAM, 'get'], capture_output=True, text=True, env=dict(self.env, ZERODRAM_MODELS=str(path)))
            self.assertEqual(r.returncode, 1)
            self.assertIn('damaged', r.stderr)

    def test_server(self):
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            Library.port = s.getsockname()[1]
        p = subprocess.Popen([PROGRAM, 'serve', '--port', str(self.port), '--threads', '2'], env=self.env, stderr=subprocess.PIPE)
        self.addCleanup(p.communicate)
        self.addCleanup(p.terminate)
        for _ in range(200):
            try:
                socket.create_connection(('127.0.0.1', self.port), 1).close()
                break
            except OSError:
                time.sleep(.05)

        def state(way):
            return next(m for m in self.get('/library')['models'] if m['id'] == way)

        def until(way, *states):
            for _ in range(400):
                if state(way)['state'] in states:
                    return state(way)
                time.sleep(.02)
            self.fail(state(way))

        all = self.get('/library')
        self.assertEqual(all['folder'], str(self.models))
        self.assertEqual({m['state'] for m in all['models']}, {'none'})
        self.assertEqual(all['models'][0]['en'], '"quoted"')
        self.assertIsNone(self.get('/engine')['model'])
        # Stopped and continued
        self.json(dict(get='slow'), '/library')
        while not (now := state('slow'))['speed']:
            self.assertIn(now['state'], ('checking', 'loading'))
            time.sleep(.01)
        r = next(m for m in self.json(dict(stop='slow'), '/library')['models'] if m['id'] == 'slow')
        self.assertEqual(r['state'], 'part')
        self.assertGreater(r['done'], 0)
        self.json(dict(get='slow'), '/library')
        self.json(dict(get='good'), '/library')
        self.json(dict(get='missing'), '/library')
        self.assertIn('404', until('missing', 'failed')['error'])
        self.assertEqual(until('slow', 'here', 'failed')['state'], 'here')
        until('good', 'here')
        self.assertEqual([m['file'] for m in self.get('/engine/models')['models']], ['good.zdram', 'slow.zdram'])
        # Opened, used, and deleted while it is open
        self.json(dict(model='good.zdram'), '/engine')
        self.json(self.ask('Hello', temperature=0))
        self.json(dict(remove='good.zdram'), '/library')
        self.assertEqual(state('good')['state'], 'none')
        self.assertIsNone(self.get('/engine')['model'])
        self.assertEqual(self.call(self.ask('Hello'))[0], 503)
        self.assertEqual([f.name for f in self.models.iterdir()], ['slow.zdram'])
        # Wrong requests
        for body, code in (dict(), 400), (dict(get=1), 400), (dict(get='other'), 400), (dict(remove='../x.zdram'), 400), (dict(remove='slow.zdram.part'), 400), (dict(remove='good.zdram'), 400):
            self.assertEqual(self.call(body, '/library')[0], code, body)
        # An unfinished download can be deleted too, and one that runs ends with the server.
        self.json(dict(remove='slow.zdram'), '/library')
        self.json(dict(get='slow'), '/library')
        while state('slow')['done'] < 40000:
            time.sleep(.01)
        p.terminate()
        self.assertEqual(p.wait(10), 0)
        self.assertGreaterEqual(arrived(self.part('slow'))[0], 40000)


if __name__ == '__main__':
    unittest.main()
