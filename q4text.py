"""The engine's tokenizer with the vocabulary of Qwen4 against the original one (tiktoken), and its chats.

    q4text.py MODEL TEXTS.npz [ROWS]        with the repository's python and tests folders in PYTHONPATH"""
import base64
import sys
import time
import unicodedata

import numpy as np
import tiktoken
from transformers import AutoTokenizer

import synthetic
import zerodram as zd
from zerodram.text import QWEN4, around, filled, from_json

model, data, rows = sys.argv[1], np.load(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 300
section = from_json(model + '/tokenizer-compat/tokenizer.json')
print(f'section: {len(section) / 1e6:.2f} MB', flush=True)
ranks = {base64.b64decode(a): int(b) for a, b in (x.split() for x in open(model + '/tiktoken.model', 'rb') if x.strip())}
tik = tiktoken.Encoding('q', pat_str=QWEN4, mergeable_ranks=ranks, special_tokens={})
synthetic.large('/content/words.zdram', text=section, layers=1, experts=0, vocab=248320, positions=2048)
rng = np.random.default_rng(0)
with zd.Model('/content/words.zdram', 1) as m:
    texts = [tik.decode([t for t in r if t < len(ranks)]) for r in np.concatenate([data['test'], data['train']])[:rows].tolist()]
    known = [i for i in range(0x110000) if unicodedata.category(chr(i)) not in ('Cn', 'Cs', 'Co')]
    everything = ''.join(map(chr, rng.permutation(known)))
    texts += [everything[i:i + 1000] for i in range(0, len(everything), 1000)]
    words = [t.decode(errors='ignore') for t in ranks]
    texts += words + [''.join(words[i] for i in some) for some in rng.integers(0, len(words), (20000, 3))]
    count, wrong, start, spent = 0, 0, time.time(), 0
    for s in texts:
        a = tik.encode(s, disallowed_special=())
        t = time.time()
        b = m.encode(s).tolist()
        spent += time.time() - t
        count += len(a)
        if a != b:
            wrong += 1
            if wrong < 6:
                k = next(i for i, (x, y) in enumerate(zip(a + [-1], b + [-1])) if x != y)
                print('different:', repr(tik.decode(a[max(0, k - 2):k + 4]))[:200], a[k:k + 4], b[k:k + 4])
    print(f'{len(texts)} texts, {count} tokens, {wrong} different, {count / spent / 1e6:.2f} million tokens per second', flush=True)
    bad = sum(m.decode_bytes([i]) != t for t, i in ranks.items())
    print(f'{bad} tokens with another text')
    nine, system = around(open(model + '/tokenizer-compat/chat_template.jinja').read(), {})
    print('texts around the messages:', nine, repr(system))

    def ours(chat, think):
        if not think:
            return m.chat(chat).tolist()
        return m.encode(filled(nine, system, [(c['role'], c['content']) for c in chat], True), special=True).tolist()
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    U, A, Y = (lambda r: lambda c: dict(role=r, content=c))('user'), (lambda c: dict(role='assistant', content=c)), \
        (lambda c: dict(role='system', content=c))
    for chat in ([U('Ciao')], [Y('Be brief.'), U('Hi')], [U('a'), A('b'), U('c')], [Y('x'), U('a <think> b'), A('b'), U('c\n')]):
        for name, more in dict(plain={}, off=dict(reasoning_effort='off'), no=dict(enable_thinking=False),
                               yes=dict(enable_thinking=True), low=dict(reasoning_effort='low'), high=dict(reasoning_effort='high')).items():
            x = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_dict=False, **more)
            x = x['input_ids'] if hasattr(x, 'keys') else x
            x = x[0] if x and isinstance(x[0], list) else x
            same = [think for think in (False, True) if ours(chat, think) == list(x)]
            print(f'{name:6s} {same} {tok.decode(list(x))!r}')
    for think in (False, True):
        print('ours', think, repr(tok.decode(ours(chat, think))), ours(chat, think)[-6:])
