"""The commands of the program. Draft models, tables of likely tokens, limits and thread counts change the speed, never
an answer. ZERODRAM_PROGRAM: another build."""
import bisect
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import hybrids
import synthetic
import zerodram as zd
from zerodram import guesses

MASK = (1 << 64) - 1
PROGRAM = os.environ.get('ZERODRAM_PROGRAM') or str(Path(zd.__file__).with_name('zerodram'))
TEXT = ['Tell me a story about a fox.', 'What is 12 times 12?', 'Scrivi una poesia sul mare.',
        'Write a function that sorts a list.', 'Who was Albert Einstein?', 'List ten animals.', 'Explain gravity.',
        'Città, naïve, 東京, 🦊 \\ "quoted"\n\ttabs']


def write_model(path, seed=3, tokens=3, **k):
    """A small random model with a tokenizer. Models with the same number `tokens` have the same tokens."""
    synthetic.compact(path, seed=seed, kv=1, calm=True, text=synthetic.tokenizer(np.random.default_rng(tokens))[0], **k)
    return str(path)


def write(m, question, temperature, seed, *rest):
    """The tokens of a question and of its answer, found without the scheduler."""
    return follow(m, m.chat([dict(role='user', content=question)]), temperature, seed, *rest)


def follow(m, ids, temperature, seed, most=60, top_k=40, top_p=.9, last=lambda token: token < 4):
    """The tokens of a text and those after it. last: is this one of the special tokens of the synthetic tokenizer?"""
    ids = ids.tolist()
    with m.session(300) as s:
        h = s.append(ids)
        for _ in range(most):
            token, score = (x[0].tolist() for x in m.select(h, top_k if temperature else 1, not temperature))
            if temperature:
                share = list(itertools.accumulate(math.exp((x - score[0]) / temperature) for x in score))
                end = bisect.bisect_left(share, top_p * share[-1])
                z = seed + 0x9E3779B97F4A7C15 * (len(ids) + 1) & MASK
                z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & MASK
                z = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
                token = token[bisect.bisect_right(share[:end], ((z ^ z >> 31) >> 11) / 2**53 * share[end]):]
            ids.append(token[0])
            if last(token[0]):
                break
            h = s.append(ids[-1:])
    return ids


def call(*args, **k):
    return subprocess.run([PROGRAM, *args], capture_output=True, timeout=100, **k)


class Program(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.model = write_model(self.dir / 'm.zdram')

    def answer(self, model, question, *options):
        """What `run` says about an answer: text, state, tokens, passes, guessed, right, drafted, .."""
        r = call('run', model, '--threads', '2', '--json', '--max-tokens', '60', '--context', '300', *options, question)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def same(self, a, b):
        self.assertEqual([a[k] for k in ('text', 'state', 'tokens')], [b[k] for k in ('text', 'state', 'tokens')])

    questions = [(q, ('--temperature', ('.8', '0')[i % 2], '--seed', str(i))) for i, q in enumerate(TEXT)]

    def test_options(self):
        """The same answer with every limit and thread count, from the command line, from standard input, and in a
        chat."""
        fixed = '--temperature', '0', '--max-tokens', '30'
        one = call('run', self.model, *fixed, TEXT[0])
        self.assertEqual(one.returncode, 0, one.stderr)
        for o in (['--memory', '1'], ['--memory', '1', '--ram-only'], ['--threads', '1'], ['--memory', '500']):
            self.assertEqual(call('run', self.model, *fixed, *o, TEXT[0]).stdout, one.stdout, o)
        self.assertEqual(call('run', self.model, *fixed, input=TEXT[0].encode()).stdout, one.stdout)
        lines = TEXT[0], '/memory', '/reset', TEXT[0], '/exit', ''
        chat = call('chat', self.model, *fixed, input='\n'.join(lines).encode())
        self.assertEqual(chat.stdout, one.stdout * 2)
        self.assertIn(b'memory of this program', chat.stderr)
        exact = str(self.dir / 'e.zdram')
        synthetic.exact(exact, seed=1, text=synthetic.tokenizer(np.random.default_rng(1))[0])
        with_limit = call('run', exact, '--memory', '1', *fixed, 'x').stdout
        self.assertEqual(call('run', exact, *fixed, 'x').stdout, with_limit)

    def test_info_and_bench(self):
        info = json.loads(call('info', self.model, '--json').stdout)
        self.assertEqual((info['kind'], info['layers'], info['tokenizer'], info['guesses']), ('compact', 3, True, 0))
        project = (Path(__file__).parent.parent / 'pyproject.toml').read_text()
        version = re.search('^version = "(.*)"$', project, re.M)[1]
        self.assertEqual(call('version').stdout.decode(), f'zerodram {version}\n')
        self.assertGreater(json.loads(call('bench', self.model, '--json').stdout)['prompt_ms'], 0)

    def test_errors(self):
        bad = self.dir / 'bad'
        bad.write_bytes(Path(self.model).read_bytes()[:-1])
        for args, code in (
                (['run', self.model, '--nonsense', '1', 'x'], 2), (['dance', self.model], 2), (['run'], 2),
                (['run', self.model, '--threads', '0', 'x'], 2), (['run', str(self.dir / 'missing'), 'x'], 1),
                (['info', str(bad)], 1), (['serve', self.model, '--host', '0.0.0.0', '--port', '1'], 1)):
            r = call(*args)
            self.assertEqual(r.returncode, code, args)
            self.assertTrue(r.stderr)

    def test_sampling(self):
        """The answers follow the rules: the best tokens up to top_k, of them the fewest with the share top_p."""
        with zd.Model(self.model, 2) as m:
            for i, (t, k, p) in enumerate(((0, 40, .9), (.8, 40, .9), (.2, 40, .9), (1.5, 5, 1), (1, 100, .5), (2, 1, .1))):
                q, seed = TEXT[i], 7**i * 1234567
                r = self.answer(self.model, q, '--temperature', str(t), '--top-k', str(k), '--top-p', str(p), '--seed',
                                str(seed))
                ids = write(m, q, t, seed, 60, k, p)
                ids = ids[len(m.chat([dict(role='user', content=q)])):]
                self.assertEqual((r['text'], r['tokens']), (m.decode(ids), len(ids)))

    def test_draft(self):
        """Any draft gives the same answer. If it knows as much as the large model, its guesses are right, up to those
        after the end of the answer."""
        other = write_model(self.dir / 'other', seed=4, dim=128, hidden=192, layers=2)
        large = write_model(self.dir / 'large', idle=15)
        drafted = right = 0
        for q, options in self.questions:
            want = self.answer(self.model, q, *options)
            for limit in ((), ('--memory', '1')):
                self.same(self.answer(self.model, q, *options, '--draft', other, *limit), want)
                r = self.answer(large, q, *options, '--draft', self.model, *limit)
                self.same(r, want)
                drafted += r['drafted']
                right += r['drafted_right']
        self.assertGreater(drafted, 30)
        self.assertGreater(right, drafted * .9)
        r = call('run', self.model, '--draft', write_model(self.dir / 'wrong', seed=4, tokens=4), 'hello')
        self.assertEqual(r.returncode, 1)
        self.assertIn(b'other tokens', r.stderr)

    def test_guesses(self):
        """A table made of the answers themselves saves passes, also if it likes another token more. A random one does
        not."""
        rows = np.full((len(TEXT), 200), -1)
        with zd.Model(self.model) as m:
            for row, (q, options) in zip(rows, self.questions):
                ids = write(m, q, float(options[1]), int(options[3]))
                row[:len(ids)] = ids
        second = [[*r[i:i + 3], (r[i + 3] + 1) % 1024] + [-1] * 196 for r in rows for i in range(196) if r[i + 3] >= 0]
        want, passes = [self.answer(self.model, q, *o) for q, o in self.questions], {}
        for name, text in (('good', np.repeat(rows, 5, 0)),
                           ('second', np.concatenate([np.repeat(rows, 3, 0), np.repeat(second, 5, 0)])),
                           ('bad', np.random.default_rng(1).integers(0, 1024, (50, 200)))):
            path = str(self.dir / name)
            guesses.attach(self.model, path, guesses.pack(text, 1024))
            passes[name] = 0
            for limit in ((), ('--memory', '1')):
                for (q, options), w in zip(self.questions, want):
                    r = self.answer(path, q, *options, *limit)
                    self.same(r, w)
                    # Without a limit the time decides how many guesses are worth a try, and the best tokens repeat
                    # themselves and are copied.
                    if limit and options[1] != '0':
                        passes[name] += r['passes']
        self.assertLess(passes['good'], passes['bad'] * .75)
        self.assertLess(passes['second'], passes['bad'] * .9)

    def test_guesses_in_a_line(self):
        """Hybrid models can take only a few tokens back, and none from before a state that they have just made. So their
        guesses follow each other, and the answers are those without any."""
        path, other = str(self.dir / 'hybrid'), str(self.dir / 'other')
        text = synthetic.tokenizer(np.random.default_rng(3))[0]
        hybrids.hybrid(path, 2, calm=True, text=text)
        hybrids.hybrid(other, 3, calm=True, text=text)
        want = []
        with zd.Model(path) as m:
            for q, o in self.questions:
                ids = write(m, q, float(o[1]), int(o[3]), 100)
                want.append(m.decode(ids[len(m.chat([dict(role='user', content=q)])):]))
        # A model that knows as much as the large one is right except where chance chooses. How many guesses there are depends on
        # measured times, so that all of them may be right.
        for draft, *limit in ((None,), (path,), (path, '--memory', '3'), (path, '--memory', '3', '--threads', '5'), (other,)):
            tokens = passes = guessed = right = 0
            for (q, options), text in zip(self.questions, want):
                with self.subTest(q, limit=limit, draft=draft and Path(draft).name):
                    r = json.loads(call('run', path, '--json', '--max-tokens', '100', '--context', '300', *options, *limit,
                                        *(['--draft', draft] if draft else []), q).stdout)
                    self.assertEqual(r['text'], text)
                    tokens, passes = tokens + r['tokens'], passes + r['passes']
                    guessed, right = guessed + r['guessed'], right + r['right']
            if draft == path and limit:
                self.assertLessEqual(right, guessed)
                self.assertLess(passes, tokens - 40)


if __name__ == '__main__':
    unittest.main()
