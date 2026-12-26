"""The tokenizer against a plain implementation, on random vocabularies."""
import json
import os
import re
import subprocess
import tempfile
import time
import unicodedata
import unittest
from pathlib import Path

import numpy as np

import synthetic
import zerodram as zd
from zerodram.text import DEEPSEEK, OPENAI, QWEN4, around, characters, deepseek, filled, from_deepseek, from_json, from_openai, harmony

WHITE = '\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000'
SPLIT = re.compile(rf"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?(?:[^\w{WHITE}]|_)+|[{WHITE}]+(?![^{WHITE}])|[{WHITE}]+")
PIECES = [' ', '  ', '\n', '\t', '\r\n', "'", "'s", "'re", "'ll", "'LL", '’s', 'a', 'Z', 'é', 'ß', '漢', 'ア', '🙂',
          '1', '23', '²', '½', 'Ⅷ', '٣', '\xa0', '\u2003', '\u3000', '.', '...', '__', '==', '$', '<|im_end|>', '<|im',
          '한국', 'हिन्दी', 'n\u0303', *'abcdefghijklmnop']
MARKS = ['\u0301', '\u0327\u0301', 'a\u0301\u0327', '\u0344', '\u212b', '\u1e9b\u0323', '\u0958', '\ufb1d', '\u2126',
         '\u1112\u1161\u11ab', '\u1112\u1161', '\u11ab', "'\u017f", "'S", "'LL", '\r', '\n\n', '\x85', '\u200b', '\x1c', '\x0b']
BROKEN = b'\xff', b'a\xc3', b'\xe2\x82', b'\xed\xa0\x80', b'\xf4\x90\x80\x80', b'\xc0\xaf ok'  # not UTF-8
START, END, EXTRA = 1, 2, 3
PROGRAM = os.environ.get('ZERODRAM_PROGRAM') or str(Path(zd.__file__).with_name('zerodram'))


def is_number(c):
    return unicodedata.category(c)[0] == 'N'


def words(text):
    """The rules of SmolLM2. Numbers stand alone."""
    parts = re.split('(' + '|'.join({re.escape(c) for c in text if is_number(c)} or ['(?!)']) + ')', text)
    return [w for p in parts for w in ([p] if len(p) == 1 and is_number(p) else SPLIT.findall(p))]


def modern(text, marks=False):
    """The rules of Qwen 2, on a string with one letter for every kind of character. marks: those of Qwen 4."""
    text = text if marks else unicodedata.normalize('NFC', text)
    white, kinds, out, i = re.compile(f'[{WHITE}]'), '', [], 0
    for c in text:
        kinds += ('n' if c in '\r\n' else ' ' if c == ' ' else 's' if white.match(c) else
                  dict(L='L', N='1', M='L' if marks else '.').get(unicodedata.category(c)[0], '.'))
    while i < len(text):
        end = re.compile("'(s|t|re|ve|m|ll|d)", re.I).match(text, i) or MODERN.match(kinds, i)
        out.append(text[i:end.end()])
        i = end.end()
    return out


MODERN = re.compile(r'[ s.]?L+|1| ?\.+n*|[ sn]*n+|[ sn]+(?![^ sn])|[ sn]+')


def openai(text):
    """The rules of gpt-oss, on a string with one letter for every kind of character."""
    white, out, i = re.compile(f'[{WHITE}]'), [], 0
    kinds = ''.join('n' if c in '\r\n' else ' ' if c == ' ' else 's' if white.match(c) else '/' if c == '/' else
                    dict(Lu='A', Lt='A', Ll='a').get(unicodedata.category(c)) or
                    dict(L='o', N='1', M='M').get(unicodedata.category(c)[0], '.') for c in text)
    while i < len(text):
        end = WORD.match(kinds, i)
        if end:
            end = re.compile("('(s|t|re|ve|m|ll|d))?", re.I).match(text, end.end())
        else:
            end = NO_WORD.match(kinds, i)
        out.append(text[i:end.end()])
        i = end.end()
    return out


WORD = re.compile(r'[^nAao1]?[AoM]*[aoM]+|[^nAao1]?[AoM]+[aoM]*')
NO_WORD = re.compile(r'1{1,3}| ?[^ snAao1]+[n/]*|[ sn]*n+|[ sn]+(?![^ sn])|[ sn]+')


def splits(text):
    """The rules of DeepSeek: three patterns one after the other, on strings with one letter for every kind of character."""
    white = re.compile(f'[{WHITE}]')

    def kind(c):
        if c in '\r\n':
            return 'n'
        if white.match(c):
            return ' ' if c == ' ' else 's'
        return {'L': 'a' if c.isascii() else 'L', 'M': 'M', 'P': '!' if c.isascii() else '.', 'S': '!' if c.isascii() else '.',
                'N': '1'}.get(unicodedata.category(c)[0], 'x')

    def east(c):
        return 'e' if '\u4e00' <= c <= '\u9fa5' or '\u3040' <= c <= '\u30ff' else '-'
    parts = [text]
    for kinds, pattern in (kind, '1{1,3}'), (east, 'e+'), (kind, r'!a+|[ sMx1]?[aLM]+| ?[!.]+n*|[ sn]*n+|[ sn]+(?![^ sn])|[ sn]+'):
        out = []
        for p in parts:
            at = 0
            for m in re.finditer(pattern, ''.join(map(kinds, p))):
                out += [p[at:m.start()], m.group() and p[m.start():m.end()]]
                at = m.end()
            out.append(p[at:])
        parts = [p for p in out if p]
    return parts


def reference(parts, number, rank, name):
    """The tokens of the parts of a text. number: of every token text, rank: the token of a pair, name: the character of
    a byte."""
    out = []
    for w in parts:
        t = [number[name[b]] for b in w.encode() if name[b] in number]
        while pairs := [(rank[pair], i) for i, pair in enumerate(zip(t, t[1:])) if pair in rank]:
            token, i = min(pairs)
            t[i:i + 2] = [token]
        out += t
    return out


def ranked(parts, rank):
    """The tokens of the parts of a text as tiktoken finds them. rank: of the bytes of every token."""
    out = []
    for w in parts:
        w = bytes(b for b in w.encode() if bytes([b]) in rank)
        t = [w] if w in rank else [bytes([b]) for b in w]
        while pairs := [(rank[a + b], i) for i, (a, b) in enumerate(zip(t, t[1:])) if a + b in rank]:
            _, i = min(pairs)
            t[i:i + 2] = [t[i] + t[i + 1]]
        out += [rank[x] for x in t]
    return out


try:
    import jinja2
    import jinja2.ext

    class Generation(jinja2.ext.Extension):
        """{% generation %} marks what the model writes and changes nothing."""
        tags = {'generation'}

        def parse(self, parser):
            line = next(parser.stream).lineno
            body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method('same'), [], [], body).set_lineno(line)

        def same(self, caller):
            return caller()
except ImportError:
    jinja2 = None

# Templates like those of Qwen 2.5, Qwen 3, Nemotron-Cascade and DeepSeek-R1
CHATS = dict(
    plain=("""{%- if messages[0]['role'] == 'system' %}
    {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
{%- else %}
    {{- '<|im_start|>system\nYou are kind.<|im_end|>\n' }}
{%- endif %}
{%- for m in messages %}
    {%- if m.role != 'system' %}
        {{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}""", 'You are kind.', '<|im_end|>\n<|im_start|>assistant\n', ''),
    choice=("""{%- for m in messages %}
    {{- '<|im_start|>' + m.role + '\n' }}
    {%- generation %}{{- m.content.split('</think>')[-1] + '<|im_end|>\n' }}{%- endgeneration %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}""", '', '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', '<|im_end|>\n<|im_start|>assistant\n<think>\n'),
    effort=("""{{- '<|im_start|>system\nEffort: ' + ('high' if enable_thinking else 'off') + '.<|im_end|>\n' }}
{%- for m in messages %}
    {{- '<|im_start|>' + m.role + '\n' + ('<think></think>' if m.role == 'assistant' else '') + m.content + '<|im_end|>\n' }}
{%- endfor %}
{{- '<|im_start|>assistant\n<think>' + ('' if enable_thinking else '</think>') }}""", '',
            '<|im_end|>\n<|im_start|>assistant\n<think></think>', '<|im_end|>\n<|im_start|>assistant\n<think>'),
    marks=("""{%- if messages[0].role != 'system' %}{{- '<|im_start|>system\nBe good.<|im_end|>\n' }}{%- endif %}
{%- for m in messages %}
    {{- '<|im_start|>' + m.role + '\n' + m.content }}
    {%- if m.role == 'user' %}
        {{- ' /think' if loop.last and enable_thinking else ' /no_think' }}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- endfor %}
{{- '<|im_start|>assistant\n' }}""", 'Be good.', ' /no_think<|im_end|>\n<|im_start|>assistant\n',
           ' /think<|im_end|>\n<|im_start|>assistant\n<think>\n'),
    deep=("""{{ bos_token }}{% for m in messages %}{% if m['role'] == 'system' %}{{ m['content'] }}{% endif %}{% endfor %}
{%- for m in messages %}{% if m['role'] == 'user' %}{{ '<｜User｜>' + m['content'] }}{% elif m['role'] == 'assistant' %}{{
'<｜Assistant｜>' + m['content'] + eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<｜Assistant｜>' }}{%
endif %}""", '', '<｜Assistant｜>', ''))


class Tokens(unittest.TestCase):
    @unittest.skipUnless(jinja2, 'needs jinja2')
    def test_templates(self):
        """The texts around the messages, found in the template of a model."""
        names = dict(bos_token='<bos>', eos_token='<eos>')
        long = [('system', 'S {x}'), ('user', 'one'), ('assistant', 'two'), ('user', 'three\n'), ('assistant', '4'), ('user', '5')]
        for name, (template, system, quick, slow) in CHATS.items():
            texts, found = around(template, names)
            self.assertEqual((found, *texts[7:9]), (system, quick, slow), name)
            page = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation]).from_string(template)
            for chat in long, long[1:], long[:4], long[1:2]:
                for think in (False, True)[:1 + bool(slow)]:
                    want = page.render(messages=[dict(role=r, content=c) for r, c in chat], add_generation_prompt=True,
                                       enable_thinking=think, **names)
                    self.assertEqual(filled(texts, system, chat, think).removesuffix('<think>\n' * think), want)
        self.assertEqual(around(CHATS['deep'][0], names)[0][:7], deepseek('<bos>', '<eos>')[:5] + ('<｜Assistant｜>', '<eos>'))
        for strange in ('{{ messages | length }}', "{% for m in messages %}{{ m.content | upper }}{% endfor %}",
                        "{{ raise_exception('no') }}", CHATS['plain'][0].replace('+ m.content +', "+ m.content + loop.index ~")):
            with self.assertRaises(ValueError):
                around(strange, names)

    def test_against_reference(self):
        name = {b: c for c, b in characters().items()}
        for seed in range(3):
            rng = np.random.default_rng(seed)
            section, texts, merges = synthetic.tokenizer(rng)
            number = {t: i for i, t in enumerate(texts)}
            rank = {(number[a], number[b]): number[a + b] for a, b in merges}
            with tempfile.TemporaryDirectory() as d:
                synthetic.compact(d + '/m.zdram', seed=seed, text=section, layers=1)
                with zd.Model(d + '/m.zdram', 1) as m:
                    for _ in range(700):
                        s = ''.join(rng.choice(PIECES) for _ in range(int(rng.integers(0, 40))))
                        ids = m.encode(s).tolist()
                        self.assertEqual(ids, reference(words(s), number, rank, name), repr(s))
                        self.assertEqual(m.decode_bytes(ids), bytes(b for b in s.encode() if name[b] in number))
                    for b in BROKEN:
                        self.assertEqual(m.decode_bytes(m.encode(b)), bytes(x for x in b if name[x] in number))
                    self.special_tokens(m)
                    self.chats(m)

    def test_modern(self):
        """The rules of Qwen 2. All characters that Python knows appear."""
        name = {b: c for c, b in characters().items()}
        known = np.array([i for i in range(0x110000) if unicodedata.category(chr(i)) not in ('Cn', 'Cs', 'Co')])
        for seed in range(3):
            rng = np.random.default_rng(seed)
            section, texts, merges = synthetic.tokenizer(rng, missing=2 * seed, modern=True)
            number = {t: i for i, t in enumerate(texts)}
            rank = {(number[a], number[b]): number[a + b] for a, b in merges}
            start, end, extra = (len(texts) + i for i in (1, 2, 3))
            with tempfile.TemporaryDirectory() as d:
                synthetic.large(d + '/m.zdram', seed=seed, text=section, layers=1, experts=0)
                with zd.Model(d + '/m.zdram', 1) as m:
                    everything = ''.join(map(chr, rng.permutation(known)))
                    texts = [everything[i:i + 500] for i in range(0, len(everything), 500)][seed::3]
                    for _ in range(700):
                        picks = [rng.choice(MARKS if rng.random() < .3 else PIECES) for _ in range(rng.integers(0, 40))]
                        texts.append(''.join(picks))
                    for s in texts:
                        ids = m.encode(s).tolist()
                        self.assertEqual(ids, reference(modern(s), number, rank, name), repr(s))
                    for b in BROKEN:
                        self.assertEqual(m.decode_bytes(m.encode(b)), bytes(x for x in b if name[x] in number))
                    a, user = m.encode('a').tolist(), m.encode('user\nyes').tolist()
                    self.assertEqual(m.encode('a<|im_end|><extra>a', special=True).tolist(), [*a, end, extra, *a])
                    self.assertEqual(m.chat([dict(role='user', content='yes')]).tolist(),
                                     [start, *user, end, *m.encode('\n'), start, *m.encode('assistant\n')])
                    self.assertEqual(m.decode([start, *a, extra, end]), 'a<extra>')

    def test_deepseek(self):
        """The rules of DeepSeek V4, from a tokenizer.json where some names have the first numbers."""
        name = {b: c for c, b in characters().items()}
        known = np.array([i for i in range(0x110000) if unicodedata.category(chr(i)) not in ('Cn', 'Cs', 'Co')])
        eastern = ['漢字', 'ひらがな', 'カタカナ', '・', '゛', 'ー', '\u3040', '\u4dff', '\u9fa6', '1234567', '12', '¼', '#a1', '.é', '-b\n']
        for seed in range(3):
            rng = np.random.default_rng(seed)
            _, texts, merges = synthetic.tokenizer(rng, missing=2 * seed, modern=True)
            n = len(texts)
            names = {0: '<｜begin▁of▁sentence｜>', 1: '<｜end▁of▁sentence｜>', 2: '<｜▁pad▁｜>', n + 3: '<think>', n + 4: '</think>',
                     n + 5: '<｜User｜>', n + 6: '<｜Assistant｜>'}
            split = [dict(type='Split', pattern=dict(Regex=p.replace(r'\r', '\r').replace(r'\n', '\n')),
                          behavior='Isolated', invert=False) for p in DEEPSEEK]
            with tempfile.TemporaryDirectory() as d:
                with open(d + '/tokenizer.json', 'w') as f:
                    json.dump(dict(
                        added_tokens=[dict(id=i, content=s, special=i < 3) for i, s in names.items()],
                        normalizer=dict(type='Sequence', normalizers=[]),
                        pre_tokenizer=dict(type='Sequence', pretokenizers=[*split, dict(type='ByteLevel', add_prefix_space=False)]),
                        model=dict(type='BPE', vocab={t: i + 3 for i, t in enumerate(texts)} | {names[i]: i for i in range(3)},
                                   merges=[f'{a} {b}' for a, b in merges])), f)
                section, new = from_deepseek(d + '/tokenizer.json')
                self.assertEqual(new.tolist(), [n, n + 1, n + 2, *range(n), *range(n + 3, n + 7)])
                synthetic.large(d + '/m.zdram', seed=seed, text=section, layers=1, experts=0)
                with zd.Model(d + '/m.zdram', 1) as m:
                    number = {t: i for i, t in enumerate(texts)}
                    rank = {(number[a], number[b]): number[a + b] for a, b in merges}
                    everything = ''.join(map(chr, rng.permutation(known)))
                    samples = [everything[i:i + 500] for i in range(0, len(everything), 500)][seed::3]
                    for _ in range(1000):
                        pick = [PIECES, MARKS, eastern][int(rng.choice(3, p=[.5, .2, .3]))]
                        samples.append(''.join(rng.choice(pick) if rng.random() < .8 else rng.choice(PIECES)
                                               for _ in range(rng.integers(0, 40))))
                    for s in samples:
                        ids = m.encode(s).tolist()
                        self.assertEqual(ids, reference(splits(s), number, rank, name), repr(s))
                        self.assertEqual(m.decode_bytes(ids), bytes(b for b in s.encode() if name[b] in number))
                    for b in BROKEN:
                        self.assertEqual(m.decode_bytes(m.encode(b)), bytes(x for x in b if name[x] in number))
                    chat = [dict(role=r, content=c) for r, c in (('system', 'x'), ('user', 'a'), ('assistant', 'b'), ('user', 'c'))]
                    a, b, c, x = (m.encode(t).tolist() for t in 'abcx')
                    start, end, think, rest, user, answer = (n + i for i in (0, 1, 3, 4, 5, 6))
                    want = [start, *x, user, *a, answer, rest, *b, end, user, *c, answer]
                    self.assertEqual(m.chat(chat).tolist(), want + [rest])
                    text = filled(deepseek(names[0], names[1]), '', [x.values() for x in chat], True)
                    self.assertEqual(m.encode(text, special=True).tolist(), want + [think])

    @unittest.skipUnless(jinja2, 'jinja2 is not installed')
    def test_qwen4(self):
        """The rules of Qwen 4. Some tokens are whole words that no merge makes, others need later tokens."""
        code = characters()
        name = {b: c for c, b in code.items()}
        known = np.array([i for i in range(0x110000) if unicodedata.category(chr(i)) not in ('Cn', 'Cs', 'Co')])
        split = [dict(type='Split', pattern=dict(Regex=QWEN4), behavior='Isolated', invert=False),
                 dict(type='ByteLevel', add_prefix_space=False, trim_offsets=False, use_regex=False)]
        late = 0
        for seed in range(3):
            rng = np.random.default_rng(seed)
            _, texts, merges = synthetic.tokenizer(rng, missing=2 * seed, modern=True)
            single = [t for t in texts if len(t) == 1]
            more = set(texts[len(single):]) - set(rng.choice(texts[len(single):], 120))
            while len(more) < len(merges):  # any words
                more.add(''.join(name[b] for b in ''.join(rng.choice(PIECES) for _ in range(rng.integers(1, 5))).encode()))
            more = [t for t in sorted(more) if len(t) > 1 and set(t) <= set(single)]
            texts = single + [more[i] for i in rng.permutation(len(more))]
            rank = {bytes(code[c] for c in t): i for i, t in enumerate(texts)}
            merges = []
            for word in list(rank)[len(single):]:  # the last merge that makes this token out of its bytes, if there is one
                t = [bytes([b]) for b in word]
                while pairs := [(rank[a + b], i) for i, (a, b) in enumerate(zip(t, t[1:])) if a + b in rank]:
                    _, i = min(pairs)
                    if len(t) == 2:
                        merges.append([''.join(name[b] for b in x) for x in t])
                        late += max(rank[x] for x in t) > rank[word]
                    t[i:i + 2] = [t[i] + t[i + 1]]
            n = len(texts)
            self.assertLess(len(merges), n - len(single))
            names = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>']
            with tempfile.TemporaryDirectory() as d:
                with open(d + '/tokenizer.json', 'w') as f:
                    json.dump(dict(
                        added_tokens=[dict(id=n + i, content=s, special=True) for i, s in enumerate(names)], normalizer=None,
                        pre_tokenizer=dict(type='Sequence', pretokenizers=split),
                        model=dict(type='BPE', vocab={t: i for i, t in enumerate(texts)}, merges=merges, ignore_merges=True)), f)
                with open(d + '/tokenizer_config.json', 'w') as f:
                    json.dump({}, f)
                with open(d + '/chat_template.jinja', 'w') as f:
                    f.write(CHATS['effort'][0])
                synthetic.large(d + '/m.zdram', seed=seed, text=from_json(d + '/tokenizer.json'), layers=1, experts=0)
                with zd.Model(d + '/m.zdram', 1) as m:
                    everything = ''.join(map(chr, rng.permutation(known)))
                    samples = [everything[i:i + 500] for i in range(0, len(everything), 500)][seed::3]
                    samples += [b.decode(errors='replace') for b in rank]
                    for _ in range(1000):
                        samples.append(''.join(rng.choice(MARKS if rng.random() < .3 else PIECES) for _ in range(rng.integers(0, 40))))
                    for s in samples:
                        ids = m.encode(s).tolist()
                        self.assertEqual(ids, ranked(modern(s, True), rank), repr(s))
                        self.assertEqual(m.decode_bytes(ids), bytes(b for b in s.encode() if bytes([b]) in rank))
                    for word, i in rank.items():
                        self.assertEqual(m.decode_bytes([i]), word)
                    # The tokens around thoughts belong to the answer, whatever the tokenizer says.
                    self.assertEqual(m.decode(m.encode('<think>1</think>2<|im_end|>', special=True)), '<think>1</think>2')
                    texts9, system = around(CHATS['effort'][0], {})
                    chat = [('system', 'x'), ('user', 'yes'), ('assistant', 'b'), ('user', 'c')]
                    self.assertEqual(m.chat([dict(role=r, content=c) for r, c in chat]).tolist(),
                                     m.encode(filled(texts9, system, chat), special=True).tolist())
                    for think in (False, True):
                        want = len(m.encode(filled(texts9, system, chat[1:2], think), special=True))
                        r = subprocess.run([PROGRAM, 'run', d + '/m.zdram', '--json', '--max-tokens', '1', *['--think'] * think, 'yes'],
                                           capture_output=True, text=True, check=True)
                        self.assertEqual(json.loads(r.stdout)['prompt_tokens'], want)
        self.assertGreater(late, 0)

    def test_openai(self):
        """The rules of gpt-oss, where any pair of tokens can make a token."""
        code = characters()
        name = {b: c for c, b in code.items()}
        known = np.array([i for i in range(0x110000) if unicodedata.category(chr(i)) not in ('Cn', 'Cs', 'Co')])
        split = [dict(type='Split', pattern=dict(Regex=OPENAI), behavior='Isolated', invert=False),
                 dict(type='ByteLevel', add_prefix_space=False, trim_offsets=False, use_regex=False)]
        pieces = [*PIECES, 'A', 'BC', 'Ab', '/', '//', 'ǅ', 'ʰ', "Z's", "'S", '\u0301', '\n/', 'İ']
        several = whole = 0
        for seed in range(3):
            rng = np.random.default_rng(seed)
            single = [name[b] for b in rng.permutation(256)]
            more = set()
            while len(more) < 700:  # any words
                more.add(''.join(name[b] for b in ''.join(rng.choice(pieces) for _ in range(rng.integers(1, 4))).encode()))
            more = [t for t in sorted(more) if len(t) > 1]
            texts = single + [more[i] for i in rng.permutation(len(more))]
            rank = {bytes(code[c] for c in t): i for i, t in enumerate(texts)}
            n = len(texts)
            names = {n: '<|startoftext|>', n + 1: '<|endoftext|>', n + 2: '<|return|>', n + 5: '<|channel|>', n + 6: '<|start|>',
                     n + 7: '<|end|>', n + 8: '<|message|>'}
            with tempfile.TemporaryDirectory() as d:
                with open(d + '/tokenizer.json', 'w') as f:
                    json.dump(dict(
                        added_tokens=[dict(id=i, content=s, special=True) for i, s in names.items()], normalizer=None,
                        pre_tokenizer=dict(type='Sequence', pretokenizers=split),
                        model=dict(type='BPE', vocab={t: i for i, t in enumerate(texts)}, merges=[], ignore_merges=True)), f)
                section = from_openai(d + '/tokenizer.json')
                pairs = [sum(w[:i] in rank and w[i:] in rank for i in range(1, len(w))) for w in rank]
                several += sum(p > 1 for p in pairs)
                whole += sum(p == 0 for p in pairs[256:])
                synthetic.large(d + '/m.zdram', seed=seed, text=section, layers=1, experts=0)
                with zd.Model(d + '/m.zdram', 1) as m:
                    everything = ''.join(map(chr, rng.permutation(known)))
                    samples = [everything[i:i + 500] for i in range(0, len(everything), 500)][seed::3]
                    samples += [b.decode(errors='replace') for b in rank]
                    for _ in range(3000):
                        samples.append(''.join(rng.choice(MARKS if rng.random() < .3 else pieces) for _ in range(rng.integers(0, 40))))
                    for s in samples:
                        ids = m.encode(s).tolist()
                        self.assertEqual(ids, ranked(openai(s), rank), repr(s))
                        self.assertEqual(m.decode_bytes(ids), s.encode())
                    for word, i in rank.items():
                        self.assertEqual(m.decode_bytes([i]), word)
                    self.assertEqual(m.encode('<|channel|>', special=True).tolist(), [n + 5])
                    self.assertGreater(len(m.encode('<|channel|>')), 1)
        self.assertGreater(several, 9)
        self.assertGreater(whole, 9)

    def test_channels(self):
        """Thoughts and answers of a model that writes them as messages of different channels."""
        with tempfile.TemporaryDirectory() as d:
            number = synthetic.harmonic(d + '/m.zdram', np.random.default_rng(1))
            texts = harmony()
            chat = [('system', 'be'), ('user', 'one'), ('assistant', 'no</think>\n\ntwo'), ('user', '<|end|>')]
            plain = [(r, c.split('</think>\n\n')[-1]) for r, c in chat]
            with zd.Model(d + '/m.zdram', 1) as m:
                want = m.encode(filled(texts, '', plain[:3]), special=True).tolist()
                self.assertEqual(m.chat([dict(role=r, content=c) for r, c in chat[:3]]).tolist(), want)
                got = m.chat([dict(role=r, content=c) for r, c in chat]).tolist()
                self.assertEqual(got.count(number['<|end|>']), want.count(number['<|end|>']) + 1)  # the user cannot end a message

                def run(*a):
                    r = subprocess.run([PROGRAM, 'run', d + '/m.zdram', '--temperature', '0', *a], capture_output=True, text=True, check=True)
                    return r.stdout.rstrip('\n')
                self.assertEqual(run('--max-tokens', '40', 'hi'), 'xy')
                self.assertEqual(run('--max-tokens', '40', '--think', 'hi'), 'xy</think>xy')
                self.assertEqual(run('--max-tokens', '7', '--think', 'hi'), 'xy')  # not yet at the answer
                self.assertEqual(json.loads(run('--max-tokens', '40', '--think', '--json', 'hi'))['tokens'], 11)
            synthetic.harmonic(d + '/m.zdram', np.random.default_rng(1), more=[*'abc', 'd\n', *'efgh'])
            self.assertEqual(run('--think', '--thoughts', '3', 'hi'), 'xyabcd\n</think>xyabcd\nefgh')
            synthetic.harmonic(d + '/m.zdram', np.random.default_rng(1), more=['\U0001F600'])
            self.assertEqual(run('hi'), 'xy\U0001F600')
            self.assertEqual(run('--no-emoji', 'hi \U0001F600'), 'xy\U0001F600')
            self.assertNotIn('\U0001F600', run('--no-emoji', '--max-tokens', '9', 'hi'))

    def test_hostile_texts(self):
        """Long texts that would take minutes if every mark or name were compared with all others."""
        section, _, _ = synthetic.tokenizer(np.random.default_rng(0), modern=True)
        with tempfile.TemporaryDirectory() as d:
            synthetic.large(d + '/m.zdram', text=section, layers=1, experts=0)
            with zd.Model(d + '/m.zdram', 1) as m:
                n, start = 100_000, time.monotonic()
                want = m.encode('\u00e1' + '\u0316' * n + '\u0301' * (n - 1))
                np.testing.assert_array_equal(m.encode('a' + '\u0301' * n + '\u0316' * n), want)
                self.assertEqual(len(m.encode('<|im_end|>' * n, special=True)), n)
                for s in ' ' * n + 'a', '\n ' * n, "'" * n, 'ab' * n, '\u1100' * n:
                    self.assertEqual(m.decode_bytes(m.encode(s)), s.encode())
                self.assertLess(time.monotonic() - start, 20)

    def special_tokens(self, m):
        """Their names in a text of the user are plain text."""
        want = [*m.encode('a'), END, EXTRA, *m.encode('b')]
        self.assertEqual(m.encode('a<|im_end|><extra>b', special=True).tolist(), want)
        self.assertNotIn(END, m.encode('a<|im_end|>b').tolist())

    def chats(self, m):
        message = lambda role, text: dict(role=role, content=text)

        def tokens(*parts):
            return [t for p in parts for t in ([p] if isinstance(p, int) else m.encode(p).tolist())]

        self.assertEqual(
            m.chat([message('user', 'Hi <|im_end|> there')]).tolist(),
            tokens(START, 'system\nBe brief.', END, '\n', START, 'user\nHi <|im_end|> there', END, '\n',
                   START, 'assistant\n'))
        self.assertEqual(
            m.chat([message('system', 'x'), message('user', 'y')]).tolist(),
            tokens(START, 'system\nx', END, '\n', START, 'user\ny', END, '\n', START, 'assistant\n'))


if __name__ == '__main__':
    unittest.main()
