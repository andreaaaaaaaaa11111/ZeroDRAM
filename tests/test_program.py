"""The commands of the program. Draft models, tables of likely tokens, limits and thread counts change the speed, never
an answer. ZERODRAM_PROGRAM: another build."""
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synthetic
import zerodram as zd
from zerodram import guesses

PROGRAM = os.environ.get('ZERODRAM_PROGRAM') or str(Path(zd.__file__).with_name('zerodram'))
TEXT = ['Tell me a story about a fox.', 'What is 12 times 12?', 'Scrivi una poesia sul mare.',
        'Write a function that sorts a list.', 'Who was Albert Einstein?', 'List ten animals.', 'Explain gravity.',
        'Città, naïve, 東京, 🦊 \\ "quoted"\n\ttabs']


def write_model(path, seed=3, tokens=3, **k):
    """A small random model with a tokenizer. Models with the same number `tokens` have the same tokens."""
    synthetic.compact(path, seed=seed, kv=1, calm=True, text=synthetic.tokenizer(np.random.default_rng(tokens))[0], **k)
    return str(path)


def call(*args, **k):
    return subprocess.run([PROGRAM, *args], capture_output=True, timeout=100, **k)


class Program(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.model = write_model(self.dir / 'm.zdram')

    def answer(self, model, question, *options):
        """What `run` says about an answer: text, state, tokens, passes, guessed, right."""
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

    def test_draft(self):
        """Any draft gives the same answer. If it is the model itself, nearly every guess is right."""
        other = write_model(self.dir / 'other', seed=4, dim=128, hidden=192, layers=2)
        guessed = right = 0
        for q, options in self.questions:
            want = self.answer(self.model, q, *options)
            for limit in ((), ('--memory', '1')):
                for draft in (self.model, other):
                    r = self.answer(self.model, q, *options, '--draft', draft, *limit)
                    self.same(r, want)
                    if draft == self.model:
                        guessed += r['guessed']
                        right += r['right']
        self.assertGreater(guessed, 100)
        self.assertGreater(right, guessed * .6)
        r = call('run', self.model, '--draft', write_model(self.dir / 'wrong', seed=4, tokens=4), 'hello')
        self.assertEqual(r.returncode, 1)
        self.assertIn(b'other tokens', r.stderr)

    def test_guesses(self):
        """A table made of the answers themselves saves passes, a random one does not."""
        rows = np.full((len(TEXT), 200), -1)
        with zd.Model(self.model) as m:
            for row, q in zip(rows, TEXT):  # the best tokens, as at temperature 0
                ids = m.chat([dict(role='user', content=q)]).tolist()
                with m.session(200) as s:
                    h = s.append(ids)
                    for _ in range(60):
                        ids.append(int(m.select(h, 1)[0][0, 0]))
                        h = s.append(ids[-1:])
                row[:len(ids)] = ids
        want, passes = [self.answer(self.model, q, *o) for q, o in self.questions], {}
        for name, text in (('good', rows), ('bad', np.random.default_rng(1).integers(0, 1024, (50, 200)))):
            path = str(self.dir / name)
            guesses.attach(self.model, path, guesses.pack(text, 1024))
            passes[name] = 0
            for limit in ((), ('--memory', '1')):
                for (q, options), w in zip(self.questions, want):
                    r = self.answer(path, q, *options, *limit)
                    self.same(r, w)
                    if options[1] == '0':  # at .8 this model writes noise
                        passes[name] += r['passes']
        self.assertLess(passes['good'], passes['bad'] * .75)


if __name__ == '__main__':
    unittest.main()
