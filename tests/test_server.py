"""The server: answers do not depend on what else runs, streams, limits, wrong requests, hang-ups, separate owners.
ZERODRAM_MODEL: a real weight file instead of a small random one. ZERODRAM_PROGRAM: another build."""
import http.client
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest

import zerodram as zd
from test_program import PROGRAM, TEXT, write_model

LOCAL = b'Host: localhost\r\n'


class Server(unittest.TestCase):
    options = ()

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.model = os.environ.get('ZERODRAM_MODEL') or write_model(cls.dir.name + '/m.zdram')
        cls.process = cls.start('--sessions', '6')
        cls.kinds = [dict(temperature=0)] * 8 + [dict(temperature=.8, seed=i) for i in range(8)]
        cls.single = [cls.answer(cls.ask(q, **k)) for q, k in zip(TEXT * 2, cls.kinds)]

    @classmethod
    def tearDownClass(cls):
        cls.process.terminate()
        log = cls.process.communicate(timeout=20)[1].decode()
        cls.dir.cleanup()
        assert cls.process.returncode == 0, (cls.process.returncode, log[-6000:])

    @classmethod
    def start(cls, *args, env=None):
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            cls.port = s.getsockname()[1]
        options = [cls.model if o == 'itself' else o for o in cls.options]
        p = subprocess.Popen([PROGRAM, 'serve', cls.model, '--port', str(cls.port), '--threads', '2', *options, *args],
                             stderr=subprocess.PIPE, env=dict(os.environ, **env or {}))
        for _ in range(400):
            try:
                socket.create_connection(('127.0.0.1', cls.port), 1).close()
                return p
            except OSError:
                time.sleep(.05)
                if p.poll() is not None:
                    raise RuntimeError(p.stderr.read())
        raise RuntimeError('no answer')

    @classmethod
    def call(cls, body=None, path='/v1/chat/completions', method='POST', head=None, raw=None):
        """Status and content."""
        c = http.client.HTTPConnection('127.0.0.1', cls.port, timeout=60)
        if raw is None and body is not None:
            raw = json.dumps(body)
        try:
            c.request(method, path, raw, {'Content-Type': 'application/json', **(head or {})})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    @classmethod
    def json(cls, *args, **k):
        status, content = cls.call(*args, **k)
        assert status == 200, (status, content)
        return json.loads(content)

    @classmethod
    def get(cls, path):
        return cls.json(None, path, 'GET')

    @staticmethod
    def ask(question, **k):
        return dict(messages=[dict(role='user', content=question)], max_tokens=40) | k

    @classmethod
    def answer(cls, body):
        return cls.json(body)['choices'][0]['message']['content']

    def raw(self, content):
        """What the server sends back until it closes the connection or pauses for a second."""
        with socket.create_connection(('127.0.0.1', self.port), 5) as s:
            s.sendall(content)
            s.settimeout(1)
            out = b''
            try:
                while part := s.recv(9999):
                    out += part
            except (socket.timeout, ConnectionResetError):
                pass
            return out

    def test_many_at_once(self):
        out = [None] * 16

        def job(i):
            out[i] = self.answer(self.ask(TEXT[i % 8], **self.kinds[i]))

        for _ in range(3):
            threads = [threading.Thread(target=job, args=(i,)) for i in range(16)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(out, self.single)
        self.assertNotEqual(self.single[:8], self.single[8:])

    def test_prompt_is_understood(self):
        with zd.Model(self.model) as m:
            for sent, seen in [(q, q) for q in TEXT + ['x' * 300]] + [('\ud83e', '\ufffd'), ('a\0b', None)]:
                usage = self.json(self.ask(sent, max_tokens=1))['usage']
                if seen:
                    want = len(m.chat([dict(role='user', content=seen)]))
                    self.assertEqual(usage['prompt_tokens'], want, seen[:20])
                self.assertEqual((usage['completion_tokens'], usage['total_tokens']), (1, usage['prompt_tokens'] + 1))

    def test_stream(self):
        body = self.ask(TEXT[2], temperature=0, stream=True, stream_options=dict(include_usage=True))
        status, content = self.call(body)
        events = [e.removeprefix('data: ') for e in content.decode().split('\n\n') if e]
        self.assertEqual((status, events[-1]), (200, '[DONE]'))
        *parts, end, usage = map(json.loads, events[:-1])
        text = ''.join(p['choices'][0]['delta'].get('content', '') for p in [*parts, end])
        self.assertEqual(text, self.single[2])
        self.assertIn(end['choices'][0]['finish_reason'], ('stop', 'length'))
        self.assertEqual(usage['choices'], [])
        self.assertGreater(usage['usage']['completion_tokens'], 0)

    def test_reuse_and_owners(self):
        """The next question of a chat uses the tokens of the last one, but only for the same user."""
        question = dict(role='user', content='A longer question, so that some of it can be used again. ' + TEXT[0])
        first = self.answer(dict(messages=[question], max_tokens=40, temperature=0))
        chat = [question, dict(role='assistant', content=first), dict(role='user', content='Go on.')]
        body = dict(messages=chat, max_tokens=20, temperature=0)
        stranger = body | dict(user='someone else')
        same, other, again = (self.json(b) for b in (body, stranger, stranger))
        cached = lambda r: r['usage']['prompt_tokens_details']['cached_tokens']
        self.assertGreater(cached(same), 30)
        self.assertEqual(cached(other), 0)
        self.assertGreater(cached(again), 30)
        for r in (other, again):
            self.assertEqual(r['choices'][0]['message'], same['choices'][0]['message'])

    def test_ends(self):
        text = self.single[4]
        word = next(text[i:i + 3] for i in range(len(text) // 2, len(text) - 3) if text[i:i + 3].isascii())
        choice = self.json(self.ask(TEXT[4], temperature=0, stop=[word]))['choices'][0]
        self.assertEqual((choice['message']['content'], choice['finish_reason']), (text[:text.find(word)], 'stop'))
        short = self.json(self.ask(TEXT[0], temperature=0, max_tokens=5))
        self.assertLessEqual(short['usage']['completion_tokens'], 5)
        plain = self.json(dict(prompt='Once upon a time', max_tokens=8, temperature=0), '/v1/completions')
        self.assertEqual(plain['object'], 'text_completion')

    def test_other_pages(self):
        self.assertTrue(self.get('/v1/models')['data'][0]['id'])
        self.assertEqual(self.get('/health')['memory']['weights_held'] > 0, '--memory' in self.options)
        self.assertIn(b'<!doctype html>', self.call(None, '/', 'GET')[1])

    def test_refused_requests(self):
        body = lambda **k: dict(body=self.ask('a', **k))
        message = lambda **m: dict(body=dict(messages=[m]))
        head = lambda **h: dict(body=self.ask('a'), head={k.replace('_', '-'): v for k, v in h.items()})
        for name, status, args in (
                ('not JSON', 400, dict(raw='{')),
                ('deep JSON', 400, dict(raw='[' * 100000)),
                ('no messages', 400, dict(body={})),
                ('wrong role', 400, message(role='x', content='a')),
                ('image', 400, message(role='user', content=[dict(type='image_url')])),
                ('temperature', 400, body(temperature=9)),
                ('several answers', 400, body(n=2)),
                ('tools', 400, body(tools=[{}])),
                ('too long', 400, dict(body=self.ask('word ' * 9000))),
                ('unknown page', 404, dict(body={}, path='/x')),
                ('method', 405, dict(method='GET')),
                ('other site', 403, head(Origin='http://evil.example')),
                ('no origin', 403, head(Origin='null')),
                ('rebinding', 403, head(Host=f'evil.example:{self.port}')),
                ('form', 415, head(Content_Type='text/plain')),
                ('huge', 413, dict(raw='', head={'Content-Length': '99999999'}))):
            with self.subTest(name):
                got, content = self.call(**args)
                self.assertEqual(got, status, content[:200])
                self.assertIn(b'error', content)

    def test_refused_http(self):
        get, post = b'GET / HTTP/1.1\r\n', b'POST /v1/completions HTTP/1.1\r\n'
        for name, status, content in (
                ('bad line', b'400', b'hello\r\n\r\n'),
                ('long header', b'431', get + LOCAL + b'A: ' + b'a' * 20000 + b'\r\n\r\n'),
                ('chunked body', b'411', post + LOCAL + b'Transfer-Encoding: chunked\r\n\r\n'),
                ('two lengths', b'400', post + LOCAL + b'Content-Length: 1\r\nContent-Length: 2\r\n\r\n'),
                ('folded header', b'400', get + LOCAL + b' x\r\n\r\n'),
                ('no host', b'403', get + b'\r\n')):
            with self.subTest(name):
                self.assertEqual(self.raw(content).split()[1], status)
        health = b'GET /health HTTP/1.1\r\n' + LOCAL
        both = self.raw(health + b'\r\n' + health + b'Connection: close\r\n\r\n')
        self.assertEqual(both.count(b'HTTP/1.1 200'), 2)

    def test_hang_up(self):
        """An answer that nobody reads stops."""
        body = self.ask('Write a very long story.', max_tokens=400, temperature=1, seed=1, stream=True)
        body = json.dumps(body).encode()
        with socket.create_connection(('127.0.0.1', self.port)) as s:
            s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\n' + LOCAL + b'Content-Type: application/json\r\n'
                      b'Content-Length: %d\r\n\r\n' % len(body) + body)
            s.recv(2000)
        for _ in range(100):
            if not self.get('/health')['sessions']['active']:
                break
            time.sleep(.05)
        else:
            self.fail('still writing')
        self.assertEqual(self.answer(self.ask(TEXT[7], temperature=0)), self.single[7])


class Drafted(Server):
    """All tests with a draft model."""
    options = '--draft', 'itself'


class Limited(Server):
    """All tests with weights and conversations on the disk."""
    options = '--memory', '1'


class Key(unittest.TestCase):
    def test_key(self):
        with tempfile.TemporaryDirectory() as d:
            Server.model = write_model(d + '/m.zdram')
            process = Server.start(env=dict(ZERODRAM_KEY='secret'))
            try:
                body = Server.ask('Hi', max_tokens=4)
                for head, status in (({}, 401), ('secreT', 401), ('secret', 200)):
                    head = {'Authorization': 'Bearer ' + head} if head else {}
                    self.assertEqual(Server.call(body, head=head)[0], status)
                self.assertEqual(Server.call(None, '/health', 'GET')[0], 401)
            finally:
                process.terminate()
                process.communicate(timeout=20)


if __name__ == '__main__':
    unittest.main()
