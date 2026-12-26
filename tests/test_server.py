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
from pathlib import Path

import numpy as np

import zerodram as zd
import synthetic
from test_program import PROGRAM, TEXT, follow, write_model
from zerodram.text import deepseek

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

    def test_tokens(self):
        """The number of tokens of texts, and of a conversation before the answer."""
        for more in {}, dict(reasoning_effort='high'):
            talk = [dict(role='system', content='Be kind.'), dict(role='user', content=TEXT[0]), dict(role='assistant', content='x'), dict(role='user', content='And?')]
            out = self.json(dict(messages=talk, texts=TEXT[:3] + ['', 'a\0b']) | more, '/engine/tokens')
            with zd.Model(self.model) as m:
                self.assertEqual(out['tokens'], [len(m.encode(x)) for x in TEXT[:3] + ['', 'a\0b']])
            self.assertEqual(out['prompt_tokens'], self.json(dict(messages=talk, max_tokens=1) | more)['usage']['prompt_tokens'])
        self.assertEqual(self.json(dict(texts=[]), '/engine/tokens'), dict(tokens=[]))
        for bad in dict(texts='a'), dict(texts=[1]), dict(messages=[]), dict(messages=[dict(role='x', content='y')]):
            self.assertEqual(self.call(bad, '/engine/tokens')[0], 400, bad)
        self.assertEqual(self.call(None, '/engine/tokens', 'GET')[0], 405)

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

    def test_progress(self):
        """How much of a long question has been read."""
        body = self.ask('word ' * 60, stream=True, max_tokens=2, stream_options=dict(include_progress=True), user='new')
        events = [json.loads(e[6:]) for e in self.call(body)[1].decode().split('\n\n') if e and e[6:] != '[DONE]']
        steps = [e['progress'] for e in events if 'progress' in e]
        self.assertTrue(all(0 <= s['done'] < s['total'] for s in steps), steps)
        self.assertEqual([s['done'] for s in steps], sorted(s['done'] for s in steps))
        self.assertTrue(all(e['choices'] for e in events if 'progress' not in e))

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

    def test_only_read(self):
        """No tokens: the text is read, so the next one that begins like it needs less time."""
        text = 'Some words that are known before the question. ' * 6
        cached = lambda r: r['usage']['prompt_tokens_details']['cached_tokens']
        for stream in (False, True):
            body = dict(messages=[dict(role='user', content=text)], max_tokens=0, user=f'early {stream}', temperature=0)
            if stream:
                events = self.call(body | dict(stream=True, stream_options=dict(include_usage=True)))[1].decode().split('\n\n')
                self.assertEqual(json.loads(events[-4][6:])['choices'][0]['finish_reason'], 'length')
                early = json.loads(events[-3][6:])
            else:
                early = self.json(body)
                self.assertEqual((early['choices'][0]['message']['content'], early['choices'][0]['finish_reason']), ('', 'length'))
            self.assertEqual(early['usage']['completion_tokens'], 0)
            again, first, other = (self.json(b) for b in (body, self.ask(text + TEXT[0], temperature=0, user=body['user']),
                                                          self.ask(text + TEXT[0], temperature=0, user=f'late {stream}')))
            self.assertEqual(cached(again), early['usage']['prompt_tokens'] - 1)
            self.assertGreater(cached(first), early['usage']['prompt_tokens'] - 20)
            self.assertEqual(cached(other), 0)
            self.assertEqual(first['choices'], other['choices'])

    def test_go_on(self):
        """An answer that was cut goes on where it ended."""
        question = dict(role='user', content=TEXT[1])
        with zd.Model(self.model) as m:
            for begin in ('Once upon', 'a\n\n1.'):
                ids = np.concatenate([m.chat([question]), m.encode(begin)])
                talk = [question, dict(role='assistant', content=begin)]
                got = self.json(dict(messages=talk, continue_final_message=True, max_tokens=20, temperature=0))
                self.assertEqual(got['usage']['prompt_tokens'], len(ids))
                self.assertEqual(got['choices'][0]['message']['content'], m.decode(follow(m, ids, 0, 0, 20)[len(ids):]))
                plain = self.json(dict(messages=talk, max_tokens=1))
                self.assertEqual(plain['usage']['prompt_tokens'], len(m.chat(talk)))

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
        about = self.get('/engine')
        self.assertEqual(about['model']['file'], Path(self.model).name)
        self.assertEqual([about['work']['tokens'] > 0, about['opening'], about['fixed']], [True, False, False])
        self.assertIn(dict(file=Path(self.model).name, bytes=os.path.getsize(self.model)), self.get('/engine/models')['models'])

    def test_view(self):
        """Pages that a model has written run in a frame that cannot reach anything."""
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=20)
        self.addCleanup(c.close)
        c.request('GET', '/view')
        r = c.getresponse()
        self.assertEqual((r.status, b'document.write' in r.read()), (200, True))
        policy = r.getheader('Content-Security-Policy')
        for rule in ('sandbox allow-scripts;', "default-src 'none'", "form-action 'none'", "frame-ancestors 'self'"):
            self.assertIn(rule, policy)
        self.assertNotIn('connect-src', policy)
        self.assertEqual(self.call({}, '/view')[0], 405)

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
                if name == 'too long':
                    self.assertEqual(json.loads(content)['error']['code'], 'context_length_exceeded')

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


class Thoughts(Server):
    """All tests with a model that thinks before its answer if it is asked to."""

    @classmethod
    def setUpClass(cls):
        cls.old, os.environ['ZERODRAM_MODEL'] = os.environ.get('ZERODRAM_MODEL'), ''
        cls.folder = tempfile.TemporaryDirectory()
        os.environ['ZERODRAM_MODEL'] = path = cls.folder.name + '/thinks.zdram'
        text = synthetic.tokenizer(np.random.default_rng(5), modern=True, frames=deepseek('<|im_start|>', '<|im_end|>'))
        synthetic.compact(path, seed=6, kv=1, calm=True, text=text[0])
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        os.environ.pop('ZERODRAM_MODEL') if cls.old is None else os.environ.update(ZERODRAM_MODEL=cls.old)
        super().tearDownClass()
        cls.folder.cleanup()

    def test_thoughts(self):
        """The prompt, and the two parts of the answer, against a plain implementation."""
        user, talk = '<｜User｜>', [dict(role='user', content='A'), dict(role='assistant', content='x</think>\n\nB'), dict(role='user', content='C')]
        both = 0
        with zd.Model(self.model) as m:
            for effort, begin in ((None, '</think>'), ('none', '</think>'), ('low', '<think>'), ('high', '<think>')):
                prompt = f'<|im_start|>{user}A<｜Assistant｜></think>B<|im_end|>{user}C<｜Assistant｜>{begin}'
                ids = m.encode(prompt, special=True)
                for seed in range(400 if begin == '<think>' else 10):
                    out = follow(m, ids, 2, seed, 40, 1000, 1, lambda t: 994 <= t < 997 or t > 1001)[len(ids):]
                    text = m.decode(out)
                    first, found, rest = text.partition('</think>') if begin == '<think>' else ('', '', text)
                    if seed >= 10 and not (found and first and rest):  # rare in the answers of a random model
                        continue
                    want = (first, rest.lstrip('\n') if found else rest)
                    both += bool(found and first and rest)
                    body = dict(messages=talk, max_tokens=40, temperature=2, top_k=1000, top_p=1, seed=seed)
                    body |= {} if effort is None else dict(reasoning_effort=effort)
                    answer = self.json(body)
                    self.assertEqual(answer['usage']['prompt_tokens'], len(ids))
                    got = answer['choices'][0]['message']
                    self.assertEqual((got.get('reasoning_content', ''), got['content']), want)
                    parts = [json.loads(e[6:]) for e in self.call(body | dict(stream=True))[1].decode().split('\n\n')[:-2]]
                    parts = [p['choices'][0]['delta'] for p in parts]
                    self.assertEqual(tuple(''.join(p.get(k, '') for p in parts) for k in ('reasoning_content', 'content')), want)
            for effort, begin in ((None, '</think>'), ('high', '<think>\n</think>\n\n')):  # an answer that goes on has no thoughts
                ids = m.encode(f'<|im_start|>{user}A<｜Assistant｜>{begin}B', special=True)
                body = dict(messages=talk[:2], continue_final_message=True, max_tokens=20, temperature=0)
                body |= {} if effort is None else dict(reasoning_effort=effort)
                got = self.json(body)
                self.assertEqual(got['usage']['prompt_tokens'], len(ids))
                self.assertEqual(got['choices'][0]['message'],
                                 dict(role='assistant', content=m.decode(follow(m, ids, 0, 0, 20, last=lambda t: 994 <= t < 997 or t > 1001)[len(ids):])))
        self.assertGreater(both, 2)


class Exchange(unittest.TestCase):
    """Models and limits change while the server runs."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        write_model(self.dir / 'a.zdram')
        write_model(self.dir / 'b.zdram', seed=4)
        text = synthetic.tokenizer(np.random.default_rng(3))[0]
        synthetic.large(self.dir / 'c.zdram', seed=5, text=text)
        (self.dir / 'broken.zdram').write_bytes(b'nothing')
        Server.model = str(self.dir)
        self.process = Server.start('--context', '400')
        self.addCleanup(self.close)
        self.want = {}
        for name in 'abc':
            with zd.Model(self.dir / f'{name}.zdram') as m:
                k = m.chat([dict(role='user', content=TEXT[0])])
                self.want[name] = m.decode(follow(m, k, 0, 0, 40)[len(k):])

    def close(self):
        self.process.terminate()
        log = self.process.communicate(timeout=20)[1].decode()
        self.assertEqual(self.process.returncode, 0, log[:9000])

    def change(self, status=200, **k):
        got, content = Server.call(k, '/engine')
        self.assertEqual(got, status, content)
        return json.loads(content)

    def answer(self):
        return Server.call(Server.ask(TEXT[0], temperature=0))

    def test_change(self):
        about = Server.get('/engine')
        self.assertEqual((about['model'], about['opening']), (None, False))
        self.assertEqual([x['file'] for x in Server.get('/engine/models')['models']], ['a.zdram', 'b.zdram', 'broken.zdram', 'c.zdram'])
        self.assertEqual(self.answer()[0], 503)
        for name in 'abcab':
            about = self.change(model=f'{name}.zdram')
            self.assertEqual(about['model']['file'], f'{name}.zdram')
            self.assertEqual(json.loads(self.answer()[1])['choices'][0]['message']['content'], self.want[name])
        for status, k in ((404, dict(model='d.zdram')), (404, dict(model='../a.zdram')), (400, dict(model='broken.zdram')),
                          (400, dict(memory=1000)), (400, dict(skip=.5)), (400, dict(prefer=9)), (400, dict(prefer=1)), (400, dict(threads=-1)), (400, dict(memory='x'))):
            with self.subTest(k):
                self.change(status, **k)
                self.assertEqual(Server.get('/engine')['model']['file'], 'b.zdram')
                self.assertEqual(json.loads(self.answer()[1])['choices'][0]['message']['content'], self.want['b'])
        for power in ('cool', 'auto', 'full'):  # this needs no other model
            about = self.change(power=power)
            self.assertIn(about['settings']['power'], (power, ''))
            self.assertGreater(about['work']['answers'], 0)
            self.assertEqual(json.loads(self.answer()[1])['choices'][0]['message']['content'], self.want['b'])
        self.change(400, power='much')
        settings = self.change(memory=10**6)['settings']
        self.assertEqual(settings['memory'], settings['least'])
        self.assertEqual(json.loads(self.answer()[1])['choices'][0]['message']['content'], self.want['b'])
        self.assertEqual(self.change(memory=0, context=300)['settings']['context'], 300)

    def test_channels(self):
        """Thoughts that are messages of another channel, as gpt-oss writes them, come like those of other models."""
        synthetic.harmonic(self.dir / 'd.zdram', np.random.default_rng(1))
        self.assertEqual(self.change(model='d.zdram')['model']['thoughts'], 'choice')
        talk = [dict(role='user', content='hi')]
        for more, want in (({}, ('', 'xy')), (dict(reasoning_effort='high'), ('xy', 'xy')), (dict(reasoning_effort='none'), ('', 'xy')),
                           (dict(reasoning_effort='high', continue_final_message=True, messages=[*talk, dict(role='assistant', content='x')]), ('', 'y')),
                           (dict(reasoning_effort='high', messages=[*talk, dict(role='assistant', content='xy</think>xy'), *talk]), ('xy', 'xy'))):
            with self.subTest(**more):
                body = dict(messages=talk, temperature=0, max_tokens=40) | more
                got = json.loads(Server.call(body)[1])['choices'][0]
                self.assertEqual((got['message'].get('reasoning_content', ''), got['message']['content'], got['finish_reason']), (*want, 'stop'))
                parts = [json.loads(e[6:]) for e in Server.call(body | dict(stream=True))[1].decode().split('\n\n')[:-2]]
                parts = [p['choices'][0]['delta'] for p in parts]
                self.assertEqual(tuple(''.join(p.get(k, '') for p in parts) for k in ('reasoning_content', 'content')), want)

    def test_long_thoughts(self):
        """After some tokens of thoughts the answer begins: at the end of a line, later at that of a sentence, and then anywhere."""
        some = [*'abcdefghijklmnopqrstuvwABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789']
        plain, talk = ['x', 'y', *some], [dict(role='user', content='hi')]
        for name, i, new, cases in (('d', 20, '!\n', ((16, 21), (21, 21), (22, 56), (0, 61))), ('e', 40, '5.', ((16, 50), (8, 41))),
                                       ('f', 40, 'k.', ((16, 41), (24, 41), (25, 60), (2, 34)))):
            tokens = plain[:i] + [new] + plain[i + 1:]
            synthetic.harmonic(self.dir / f'{name}.zdram', np.random.default_rng(1), more=tokens[2:])
            self.change(model=f'{name}.zdram')
            for budget, count in cases:
                with self.subTest(new=new, budget=budget):
                    body = dict(messages=talk, temperature=0, reasoning_effort='high', thinking_budget=budget)
                    got = json.loads(Server.call(body)[1])
                    text = got['choices'][0]['message']
                    self.assertEqual((text['reasoning_content'].rstrip('\n'), text['content']), (''.join(tokens[:count]).rstrip('\n'), ''.join(tokens)))
                    self.assertEqual(got['choices'][0]['finish_reason'], 'stop')
                    parts = [json.loads(e[6:]) for e in Server.call(body | dict(stream=True))[1].decode().split('\n\n')[:-2]]
                    self.assertEqual(''.join(p['choices'][0]['delta'].get('content', '') for p in parts), text['content'])

    def test_emojis(self):
        """A model that wants to write one: the best other token follows, unless the user has written this emoji."""
        smile, talk = '\U0001F600', [dict(role='user', content='hi')]
        number = synthetic.harmonic(self.dir / 'd.zdram', np.random.default_rng(1), more=[smile])
        self.change(model='d.zdram')

        def answer(messages=talk, **k):
            return json.loads(Server.call(dict(messages=messages, max_tokens=12) | k)[1])['choices'][0]['message']['content']
        for k in ({}, dict(emoji=True)):
            self.assertEqual(answer(temperature=0, **k), 'xy' + smile)
        with zd.Model(self.dir / 'd.zdram') as m, m.session(300) as s:
            h = s.append(m.chat(talk).tolist() + [number['x'], number['y']])
            best = [t for t in m.select(h, 9, True)[0][0].tolist() if smile not in m.decode([t])][0]
            want = 'xy' + m.decode([best] * 10)
        self.assertNotIn(smile, want)
        self.assertEqual(answer(temperature=0, emoji=False), want)
        for seed in range(20):
            self.assertNotIn(smile, answer(temperature=1.5, seed=seed, emoji=False))
        self.assertEqual(answer([dict(role='user', content='what is \u2705 and ' + smile + '?')], temperature=0, emoji=False), 'xy' + smile)
        self.assertNotIn(smile, answer([dict(role='user', content='what is \u2705?')], temperature=0, emoji=False))
        self.assertNotIn(smile, answer([*talk, dict(role='assistant', content=smile), *talk], temperature=0, emoji=False))

    def test_experts(self):
        about = self.change(model='c.zdram')['model']
        for _ in range(100):
            seen = Server.call(None, '/engine/experts', 'GET')[1]
            if all(x & 128 for x in seen):
                break
            time.sleep(.05)
        self.assertEqual(len(seen), about['layers'] * about['experts'])
        self.assertTrue(all(x == 128 for x in seen))
        self.answer()
        used = sum((x & 127) > 0 for x in Server.call(None, '/engine/experts', 'GET')[1])
        self.assertGreater(used, about['layers'])
        work = Server.get('/engine')['work']
        self.assertGreater(work['experts'], 0)
        # With little memory only some of them fit.
        about = self.change(memory=10**6)
        self.assertEqual(json.loads(self.answer()[1])['choices'][0]['message']['content'], self.want['c'])
        seen = Server.call(None, '/engine/experts', 'GET')[1]
        self.assertTrue(0 < sum(x >> 7 for x in seen) < len(seen))

    def test_during_answers(self):
        """An exchange ends the answers of the old model, and nobody gets a mixture."""
        self.change(model='a.zdram')
        out, stop = [], threading.Event()
        self.addCleanup(stop.set)

        def ask():
            while not stop.is_set():
                status, content = self.answer()
                out.append((status, json.loads(content)))

        def good():
            return {x['choices'][0]['message']['content'] for status, x in out[:] if status == 200}

        threads = [threading.Thread(target=ask) for _ in range(6)]
        for t in threads:
            t.start()
        refused = 0
        for i in range(12):
            status, _ = Server.call(dict(model='ab'[i % 2 ^ 1] + '.zdram'), '/engine')
            self.assertIn(status, (200, 409))
            refused += status == 409
            time.sleep(.03)
        for name in 'ab':  # a slow computer may not have finished any answer of one of them
            self.change(model=name + '.zdram')
            end = time.monotonic() + 40
            while self.want[name] not in good() and time.monotonic() < end:
                time.sleep(.05)
        stop.set()
        for t in threads:
            t.join()
        self.assertEqual(good(), {self.want['a'], self.want['b']})
        self.assertTrue(all(status in (200, 503) for status, _ in out))
        self.assertEqual(refused, 0)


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
