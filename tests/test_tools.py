"""The command line: from a small random GGUF or ONNX model to weight files."""
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import synthetic
import zerodram as zd
from zerodram import guesses
from zerodram.teacher import Net, load


def gguf(path, seed=0, dim=192, hidden=256, layers=2, vocab=1024, kv=1):
    """A random Llama-type model with F32 tensors and a tokenizer."""
    rng = np.random.default_rng(seed)
    _, tokens, merges = synthetic.tokenizer(rng, vocab)
    noise = lambda *s: rng.normal(size=s).astype('<f4')
    tensors = {'token_embd.weight': noise(vocab, dim) * np.exp(.4 * noise(vocab, 1)),
               'output_norm.weight': np.exp(.2 * noise(dim)) * 3}
    products = dict(attn_q=(dim, dim, 1), attn_k=(kv * 64, dim, 1), attn_v=(kv * 64, dim, 1),
                    attn_output=(dim, dim, .4), ffn_gate=(hidden, dim, 1), ffn_up=(hidden, dim, 1),
                    ffn_down=(dim, hidden, .4))
    for i in range(layers):
        for name in ('attn_norm', 'ffn_norm'):
            tensors[f'blk.{i}.{name}.weight'] = np.exp(.2 * noise(dim))
        for name, (outputs, inputs, size) in products.items():
            tensors[f'blk.{i}.{name}.weight'] = noise(outputs, inputs) * np.float32(size / inputs**.5)

    def text(s):
        return struct.pack('<Q', len(s.encode())) + s.encode()

    def value(v):
        if isinstance(v, str):
            return struct.pack('<I', 8) + text(v)
        if isinstance(v, float):
            return struct.pack('<If', 6, v)
        if isinstance(v, int):
            return struct.pack('<II', 4, v)
        if isinstance(v[0], str):
            return struct.pack('<IIQ', 9, 8, len(v)) + b''.join(map(text, v))
        return struct.pack('<IIQ', 9, 5, len(v)) + np.array(v, '<i4').tobytes()

    meta = {
        'llama.block_count': layers, 'llama.attention.head_count': dim // 64, 'llama.attention.head_count_kv': kv,
        'llama.rope.freq_base': 130000., 'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'smollm',
        'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.token_type': [3] * 4 + [1] * (vocab - 4),
        'tokenizer.ggml.merges': [' '.join(x) for x in merges], 'tokenizer.ggml.bos_token_id': 1,
        'tokenizer.ggml.eos_token_id': 2,
        'tokenizer.chat_template': "{{'<|im_start|>system\nBe brief.<|im_end|>' if x}} message['role']"}
    head = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(meta))
    head += b''.join(text(k) + value(v) for k, v in meta.items())
    at = 0
    for name, x in tensors.items():
        head += text(name) + struct.pack(f'<I{x.ndim}QIQ', x.ndim, *x.shape[::-1], 0, at)
        at += (x.nbytes + 31) // 32 * 32
    with open(path, 'wb') as f:
        f.write(head + bytes(-len(head) % 32))
        for x in tensors.values():
            f.write(x.astype('<f4').tobytes() + bytes(-x.nbytes % 32))


def onnx(path, m):
    """An INT8 export with the names that the converter looks for. m: see synthetic.int8."""
    from onnx import helper, numpy_helper, save
    items, nodes = [], []

    def item(name, value):
        items.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    for i, l in enumerate(m['layers']):
        item(f'model.layers.{i}.input_layernorm.weight', l['n1'])
        item(f'model.layers.{i}.post_attention_layernorm.weight', l['n2'])
        for name in synthetic.NAMES:
            w, scale = l[name]
            block = 'self_attn' if name[0] in 'qkvo' else 'mlp'
            base = f'model.layers.{i}.{block}.{name}.weight'
            item(base + '_scale', scale)
            inputs = 'x', item(base + '_quantized', w), 'zero', item(base + '_zero_point', np.int8(0))
            nodes.append(helper.make_node('MatMulInteger', inputs, [base + '_out'],
                                          name=f'/model/layers.{i}/{block}/{name}/MatMul_quant'))
    item('model.norm.weight', m['norm'])
    for name, value in (('quantized', m['table']), ('scale', m['scale']), ('zero_point', np.uint8(m['zero']))):
        item('model.embed_tokens.weight_' + name, value)
    speed = item('speed', (1 / m['theta']**(np.arange(0, 64, 2) / 64)).astype('f')[None, :, None])
    nodes.append(helper.make_node('Expand', [speed, 'shape'], ['speeds'], name='/model/rotary_emb/Expand'))
    save(helper.make_model(helper.make_graph(nodes, 'test', [], [], items)), str(path))


class Tools(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def call(self, command, *files, **options):
        """Runs python -m zerodram and returns what it prints. Names without a folder belong to the test folder."""
        args = [str(self.dir / f) for f in files]
        for k, v in options.items():
            args += ['--' + k.replace('_', '-')] + ([] if v is True else [str(v)])
        path = os.pathsep.join([str(Path(zd.__file__).parents[1]), os.environ.get('PYTHONPATH', '')])
        r = subprocess.run([sys.executable, '-m', 'zerodram', command, *args], env=dict(os.environ, PYTHONPATH=path),
                           capture_output=True, text=True, timeout=100)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_compress(self):
        """Smaller steps give smaller errors and larger files. The storage changes the size only."""
        gguf(self.dir / 'm.gguf')
        rng = np.random.default_rng(1)
        np.save(self.dir / 'rows.npy', rng.integers(4, 1024, (96, 65)))
        m, ids = load(self.dir / 'm.gguf'), rng.integers(4, 1024, 64)
        want = Net(m, 64).hidden(ids[None]) @ m['table'].T
        size, error = {}, {}
        for step in (1e-6, 1e-3):
            for storage in ({}, dict(plain=True)):
                options = dict(samples=self.dir / 'rows.npy', layers=step, table=step, cache=8, license='none')
                options.update(storage)
                size[step, len(storage)] = self.call('compress', 'm.gguf', 'c.zdram', **options)['bytes']
                with zd.Model(self.dir / 'c.zdram', 2) as c, c.session(64) as s:
                    got = np.stack([c.scores(s.append([t])) for t in ids])
                    e = float(np.abs(got - want).mean() / np.abs(want).std())
                    self.assertEqual(error.setdefault(step, e), e)
                    self.assertEqual((c.note()['license'], c.decode(c.encode('hello'))), ('none', 'hello'))
        self.assertLess(error[1e-6], .03)
        self.assertLess(error[1e-6], error[1e-3] * .6)
        self.assertLess(size[1e-3, 0], size[1e-6, 0] * .7)
        self.assertLess(size[1e-3, 0], size[1e-3, 1])

    @unittest.skipUnless(importlib.util.find_spec('onnx'), 'needs the package onnx')
    def test_convert(self):
        m = synthetic.int8(seed=3, theta=130000.)
        onnx(self.dir / 'm.onnx', m)
        ids = np.random.default_rng(3).integers(0, 1024, 40)
        synthetic.cv.write_exact(self.dir / 'direct.zdram', m)
        with zd.Model(self.dir / 'direct.zdram') as d, d.session(40) as s:
            want = s.append(ids).tobytes()
        for storage in ({}, dict(plain=True)):
            r = self.call('convert', 'm.onnx', 'e.zdram', positions=300, name='a name', license='none', **storage)
            self.assertEqual(r['bytes'], (self.dir / 'e.zdram').stat().st_size)
            with zd.Model(self.dir / 'e.zdram') as e, e.session(40) as s:
                self.assertEqual(s.append(ids).tobytes(), want)
                note = e.note()
                self.assertEqual((e.kind, e.positions, note['source'], note['license']),
                                 ('exact', 300, 'a name', 'none'))

    def test_samples_and_guesses(self):
        """Text files, and chats that the model writes with given questions or alone, are samples and make a table."""
        rng = np.random.default_rng(2)
        synthetic.compact(self.dir / 'c.zdram', seed=2, calm=True, text=synthetic.tokenizer(rng)[0], positions=600)
        (self.dir / 't.txt').write_text('A line of text. ' * 600)
        (self.dir / 'q.txt').write_text('Who?\nWhy?\n')
        self.call('samples', 'c.zdram', 'rows.npy', 't.txt', prompts=self.dir / 'q.txt', chats=5, length=64, windows=7)
        self.assertEqual(np.load(self.dir / 'rows.npy').shape, (12, 65))
        self.call('samples', 'c.zdram', 'rows.npy', chats=3, length=99)
        self.assertEqual(np.load(self.dir / 'rows.npy').shape, (3, 100))
        r = self.call('guesses', 'c.zdram', 'g.zdram', tokens=3000, save=self.dir / 'own.npy')
        self.assertEqual(np.load(self.dir / 'own.npy').shape, (3000 // 513, 513))
        self.assertEqual(r['bytes'], (self.dir / 'g.zdram').stat().st_size)
        self.call('guesses', 'c.zdram', 'h.zdram', rows=self.dir / 'own.npy')
        self.assertEqual((self.dir / 'h.zdram').read_bytes(), (self.dir / 'g.zdram').read_bytes())
        self.call('repack', 'g.zdram', 'p.zdram', plain=True)
        self.assertEqual(guesses.section_of(self.dir / 'p.zdram'), guesses.section_of(self.dir / 'g.zdram'))

    def test_table(self):
        """The table in the file answers like the entries it was made of, from memory and from the disk, and changes
        nothing else in the file."""
        rng = np.random.default_rng(6)
        steps = np.cumsum(rng.integers(1, 4, (40, 200)), 1) * 7 % 1024
        rows = np.where(rng.random((40, 200)) < .7, steps, rng.integers(0, 1024, (40, 200)))
        rows[3, 50:] = -1  # a shorter text
        want = {}
        for order, key, token, chance in zip(*(x.tolist() for x in guesses.entries(rows)[:4])):
            want.setdefault((order, key), []).append((token, min(int(chance * 8), 7) / 8 + .0625))
        self.assertEqual(max(map(len, want.values())), guesses.TOP)
        count, ids = sum(map(len, want.values())), rng.integers(0, 1024, 50)
        kept = struct.unpack('<4I', guesses.pack(rows, 1024)[:16])[2]
        self.assertTrue(.85 * count < kept <= count, kept / count)  # some of little value find no room
        with mock.patch.object(guesses, 'FULL', .1):
            section = guesses.pack(rows, 1024)
        self.assertEqual(struct.unpack('<4I', section[:16])[2], count)
        plain, table, copy = (self.dir / name for name in ('plain', 'table', 'copy'))
        for make in (synthetic.compact, synthetic.exact):
            make(plain, seed=6)
            guesses.attach(plain, table, section)
            guesses.attach(table, copy, section)
            self.assertEqual(table.read_bytes(), copy.read_bytes())
            guesses.attach(table, copy, b'')
            self.assertEqual(plain.read_bytes(), copy.read_bytes())
            with zd.Model(plain, 2) as m, m.session(60) as s:
                state = s.append(ids).tobytes()
                self.assertEqual(m.guess(ids), [])
            with zd.Model(table, 2, memory=1) as m:
                least, held = m.stats()['least'], m.stats()['weights_held']
            for memory in (0, 1, least + len(section)):  # the last one keeps the table in memory
                with zd.Model(table, 2, memory=memory) as m, m.session(60) as s:
                    if memory > 1:
                        self.assertGreaterEqual(m.stats()['weights_held'], held + len(section))
                    self.assertEqual(s.append(ids).tobytes(), state)
                    self.assertEqual(m.guess([]), [])
                    self.compare(m, rows, want)

    def compare(self, m, rows, want):
        """Longer contexts come first, and shorter ones share the rest of the chance."""
        other = seen = 0
        for r in rows:
            r = r[r >= 0].tolist()
            for i in range(1, len(r)):
                chances, left = {}, 1
                for n in range(min(i, 3), 0, -1):
                    found = want.get((n, sum(t << 20 * j for j, t in enumerate(r[i - 1::-1][:n]))), [])
                    for token, chance in found:
                        chances[token] = chances.get(token, 0) + left * chance
                    left *= max(0, 1 - sum(chance for _, chance in found))
                got = m.guess(r[:i], 48)
                self.assertEqual([x for _, x in got], sorted((x for _, x in got), reverse=True))
                self.assertEqual(m.guess(r[:i]), got[:1])
                other += dict((t, round(x, 4)) for t, x in got) != {t: round(x, 4) for t, x in chances.items()}
                seen += 1
        self.assertLess(other, .02 * seen)  # a few contexts have the same check


if __name__ == '__main__':
    unittest.main()
