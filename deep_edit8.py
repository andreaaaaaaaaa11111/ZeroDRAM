"""Tests for the tokenizer rules of DeepSeek. Run once in the worktree deep."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('tests/test_text.py',
    ('"""The tokenizer against a plain implementation, on random vocabularies."""\nimport re\n',
     '"""The tokenizer against a plain implementation, on random vocabularies."""\nimport json\nimport re\n'),
    ("from zerodram.text import around, characters, deepseek, filled\n",
     "from zerodram.text import DEEPSEEK, around, characters, deepseek, filled, from_deepseek\n"),
    ("""MODERN = re.compile(r'[ s.]?L+|1| ?\\.+n*|[ sn]*n+|[ sn]+(?![^ sn])|[ sn]+')
""", """MODERN = re.compile(r'[ s.]?L+|1| ?\\.+n*|[ sn]*n+|[ sn]+(?![^ sn])|[ sn]+')


def splits(text):
    \"\"\"The rules of DeepSeek: three patterns one after the other, on strings with one letter for every kind of character.\"\"\"
    white = re.compile(f'[{WHITE}]')

    def kind(c):
        if c in '\\r\\n':
            return 'n'
        if white.match(c):
            return ' ' if c == ' ' else 's'
        return {'L': 'a' if c.isascii() else 'L', 'M': 'M', 'P': '!' if c.isascii() else '.', 'S': '!' if c.isascii() else '.',
                'N': '1'}.get(unicodedata.category(c)[0], 'x')

    def east(c):
        return 'e' if '\\u4e00' <= c <= '\\u9fa5' or '\\u3040' <= c <= '\\u30ff' else '-'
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
"""),
    ("""    def test_hostile_texts(self):
""", """    def test_deepseek(self):
        \"\"\"The rules of DeepSeek V4, from a tokenizer.json where some names have the first numbers.\"\"\"
        name = {b: c for c, b in characters().items()}
        known = np.array([i for i in range(0x110000) if unicodedata.category(chr(i)) not in ('Cn', 'Cs', 'Co')])
        eastern = ['漢字', 'ひらがな', 'カタカナ', '・', '゛', 'ー', '\\u3040', '\\u4dff', '\\u9fa6', '1234567', '12', '¼', '#a1', '.é', '-b\\n']
        for seed in range(3):
            rng = np.random.default_rng(seed)
            _, texts, merges = synthetic.tokenizer(rng, missing=2 * seed, modern=True)
            n = len(texts)
            names = {0: '<｜begin▁of▁sentence｜>', 1: '<｜end▁of▁sentence｜>', 2: '<｜▁pad▁｜>', n + 3: '<think>', n + 4: '</think>',
                     n + 5: '<｜User｜>', n + 6: '<｜Assistant｜>'}
            split = [dict(type='Split', pattern=dict(Regex=p), behavior='Isolated', invert=False) for p in DEEPSEEK]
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
                    self.assertEqual(m.chat(chat, think=True).tolist(), want + [think])

    def test_hostile_texts(self):
"""),
)
