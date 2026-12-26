"""The converter for gpt-oss, with a small model of random weights in the format of the original."""
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'large'))
import gptoss
import synthetic
import zerodram as zd
from zerodram.large import repack, write_large


def original(folder, seed=0, D=128, H=6, G=3, E=32, M=96, L=3, V=544):
    """Writes a model like those of OpenAI."""
    rng, names, data, at = np.random.default_rng(seed), {}, [], 0

    def put(name, x, kind='BF16'):
        nonlocal at
        b = (np.asarray(x, '<f4').view('<u4') >> 16).astype('<u2').tobytes() if kind == 'BF16' else x.astype('u1').tobytes()
        names[name] = dict(dtype=kind, shape=list(x.shape), data_offsets=[at, at + len(b)])
        data.append(b)
        at += len(b)
    noise = lambda size, *s: size * rng.normal(size=s) * np.exp(.3 * rng.normal(size=(*s[:-1], 1)))
    for i in range(L):
        p = f'model.layers.{i}.'
        for n, a, b in ('q', H * 64, D), ('k', G * 64, D), ('v', G * 64, D), ('o', D, H * 64):
            put(p + f'self_attn.{n}_proj.weight', noise(1 / b**.5, a, b))
            put(p + f'self_attn.{n}_proj.bias', noise(.1, a))
        put(p + 'self_attn.sinks', noise(2, H))
        put(p + 'mlp.router.weight', noise(2 / D**.5, E, D))
        put(p + 'mlp.router.bias', noise(.1, E))
        for n, a, b in ('gate_up', 2 * M, D), ('down', D, M):
            blocks = rng.integers(0, 256, (E, a, b // 32, 16))
            blocks[rng.random((E, a, b // 32)) < .02] = 0x80  # numbers that are all zero
            put(p + f'mlp.experts.{n}_proj_blocks', blocks, 'U8')
            put(p + f'mlp.experts.{n}_proj_scales', rng.integers(118, 125, (E, a, 1)) + rng.integers(-4, 1, (E, a, b // 32)), 'U8')
            put(p + f'mlp.experts.{n}_proj_bias', noise(.2, E, a))
        for n in 'input', 'post_attention':
            put(p + n + '_layernorm.weight', np.exp(noise(.3, D)))
    put('model.norm.weight', np.exp(noise(.3, D)))
    put('model.embed_tokens.weight', noise(1, V, D))
    put('lm_head.weight', noise(.2, V, D))
    head = json.dumps(names).encode()
    (folder / 'model.safetensors').write_bytes(struct.pack('<Q', len(head)) + head + b''.join(data))
    (folder / 'config.json').write_text(json.dumps(dict(
        model_type='gpt_oss', num_attention_heads=H, num_key_value_heads=G, head_dim=64, num_hidden_layers=L, hidden_size=D, intermediate_size=M, vocab_size=V,
        rope_theta=150000, rms_norm_eps=1e-5, sliding_window=128, num_experts_per_tok=4, num_local_experts=E, swiglu_limit=7.0,
        hidden_act='silu', tie_word_embeddings=False, layer_types=['sliding_attention', 'full_attention'] * (L // 2) + ['sliding_attention'] * (L % 2),
        rope_scaling=dict(beta_fast=32.0, beta_slow=1.0, factor=32.0, original_max_position_embeddings=4096, rope_type='yarn', truncate=False))))


class Conversion(unittest.TestCase):
    def test_conversion(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            original(folder)
            w = gptoss.Weights(folder)
            rng = np.random.default_rng(2)
            seen = gptoss.measure(w, [rng.integers(0, 544, 200) for _ in range(4)])
            self.assertAlmostEqual(seen['often'].sum(1).max(), 4)
            m = gptoss.model(w, Namespace(fine=.005, last=.002, first=.002, cache=8), seen)
            experts = [gptoss.one(w, i, e, m['layers'][i]['z2']) for i in range(3) for e in range(32)]
            write_large(folder / 'm.zdram', m, experts, 1024)
            text = np.random.default_rng(1).integers(0, 544, 300)
            source = gptoss.Original(w)
            want, = source.run([text])
            with zd.Model(folder / 'm.zdram') as model, model.session(400) as s:
                got = np.concatenate([zd.run([(s, text[a:a + 100])])[0] for a in range(0, 300, 100)])
                a, b = source.scores(want), model.scores(got)
            far = np.abs(a - b).max(1) / np.abs(a).max(1)
            kl, same = gptoss.compare(a, b)
            # The engine rounds the inputs of every matrix to 8 bits, and random weights make such errors larger with every layer.
            print(f'far {np.median(far):.4f}, KL {kl.mean():.4f}, same {same.mean():.3f}')
            self.assertLess(np.median(far), .1)
            self.assertLess(kl.mean(), .1)
            self.assertGreater(same.mean(), .85)
            self.exact(folder, w)
            with self.assertRaisesRegex(ValueError, 'as small as they get'):
                repack(folder / 'm.zdram', folder / 'packed.zdram')
            self.same(w, text, seen)

    def same(self, w, text, seen):
        """Without any rounding the reference of the engine's tests and that of the converter give the same."""
        source, r = gptoss.Original(w), None
        real, gptoss.grid = gptoss.grid, lambda w, step, threads=4: (w.astype('d'), np.zeros((len(w) // 4, w.shape[1] // 32)), np.ones(w.shape[1]))
        try:
            m = gptoss.model(w, Namespace(fine=.01, last=.01, first=.01, cache=8), seen)
        finally:
            gptoss.grid = real

        def matrix(i, e, name):
            x, bias = source.matrix(i, e, name)
            if name == 'gate_up':
                bias = bias + x.astype('d') @ m['layers'][i]['z2']
            order = gptoss.columns(len(x) // 2) if name == 'gate_up' else np.arange(len(x))
            return x[order].T.astype('d'), None, np.ones(len(x)), bias[order].astype('d')
        m['experts'] = [(matrix(i, e, 'gate_up'), matrix(i, e, 'down'), np.zeros(96)) for i in range(3) for e in range(32)]
        r = synthetic.LargeReference(m)
        r.store = lambda x, bits: x
        r.product = lambda x, w: (x @ w[0]) * w[2] + w[3]
        got, (want,) = r.run(text) * seen['z'][1], source.run([text])
        self.assertLess(np.median(np.abs(got - want).max(1) / np.abs(want).max(1)), .001)

    def exact(self, folder, w):
        """The numbers of the experts in the file are those of the original."""
        import ctypes
        from zerodram.core import library
        dll, source = library(), gptoss.Original(w)
        h = dll.zd_open(str(folder / 'm.zdram').encode(), 0, 0, 0)
        try:
            for e in range(32):
                for i, name in enumerate(('gate_up', 'down')):
                    x, _ = source.matrix(1, e, name)
                    n, k = x.shape
                    if not i:
                        x = x[gptoss.columns(n // 2)]
                    o = np.empty((n // 32, k // 4, 32, 4), 'i2')
                    self.assertEqual(dll.zd_unfold(h, 1, 4 + 2 * e + i, ctypes.c_void_p(o.ctypes.data)), 0)
                    got = o.transpose(0, 2, 1, 3).reshape(n, k).astype('d')
                    scale = np.abs(x).max(1) / np.abs(got).max(1)
                    self.assertTrue(np.array_equal(got * scale[:, None], x))
        finally:
            dll.zd_close(h)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'), 'needs torch and transformers')
class Published(unittest.TestCase):
    def test_transformers(self):
        """The reference of the converter gives what the published code gives."""
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            original(folder)
            w = gptoss.Weights(folder)
            source = gptoss.Original(w)
            model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(folder), attn_implementation='eager').float().eval()
            state = {}
            for name in model.state_dict():
                part = name.split('.')[-1]
                if part in ('gate_up_proj', 'down_proj'):
                    layer = int(name.split('.')[2])
                    state[name] = np.stack([source.matrix(layer, e, part[:-5])[0].T for e in range(32)])
                else:
                    state[name] = w(name)
            model.load_state_dict({k: torch.tensor(np.ascontiguousarray(v)) for k, v in state.items()})
            text = np.random.default_rng(1).integers(0, 544, 300)
            with torch.no_grad():
                want = model(torch.tensor(text)[None], use_cache=False).logits[0].float().numpy()
            got = source.scores(source.run([text])[0])
            far = np.abs(want - got).max(1) / np.abs(want).max(1)
            print(f'against transformers: median {np.median(far):.1e}, worst {far.max():.1e}')
            self.assertLess(np.median(far), 1e-4)
            self.assertLess(far.max(), .01)


if __name__ == '__main__':
    unittest.main()
