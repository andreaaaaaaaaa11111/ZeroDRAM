"""The tokenizer against a plain implementation, on random vocabularies."""
import re
import tempfile
import unicodedata
import unittest

import numpy as np

import synthetic
import zerodram as zd
from zerodram.text import characters

WHITE = '\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000'
SPLIT = re.compile(rf"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?(?:[^\w{WHITE}]|_)+|[{WHITE}]+(?![^{WHITE}])|[{WHITE}]+")
PIECES = [' ', '  ', '\n', '\t', '\r\n', "'", "'s", "'re", "'ll", "'LL", '’s', 'a', 'Z', 'é', 'ß', '漢', 'ア', '🙂',
          '1', '23', '²', '½', 'Ⅷ', '٣', '\xa0', '\u2003', '\u3000', '.', '...', '__', '==', '$', '<|im_end|>', '<|im',
          '한국', 'हिन्दी', 'n\u0303', *'abcdefghijklmnop']
BROKEN = b'\xff', b'a\xc3', b'\xe2\x82', b'\xed\xa0\x80', b'\xf4\x90\x80\x80', b'\xc0\xaf ok'  # not UTF-8
START, END, EXTRA = 1, 2, 3


def is_number(c):
    return unicodedata.category(c)[0] == 'N'


def reference(text, number, rank, name):
    """The tokens of a text. number: of every token text, rank: the token of a pair, name: the character of a byte."""
    parts = re.split('(' + '|'.join({re.escape(c) for c in text if is_number(c)} or ['(?!)']) + ')', text)
    # Numbers stand alone.
    words = [w for p in parts for w in ([p] if len(p) == 1 and is_number(p) else SPLIT.findall(p))]
    out = []
    for w in words:
        t = [number[name[b]] for b in w.encode() if name[b] in number]
        while pairs := [(rank[pair], i) for i, pair in enumerate(zip(t, t[1:])) if pair in rank]:
            token, i = min(pairs)
            t[i:i + 2] = [token]
        out += t
    return out


class Tokens(unittest.TestCase):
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
                        self.assertEqual(ids, reference(s, number, rank, name), repr(s))
                        self.assertEqual(m.decode_bytes(ids), bytes(b for b in s.encode() if name[b] in number))
                    for b in BROKEN:
                        self.assertEqual(m.decode_bytes(m.encode(b)), bytes(x for x in b if name[x] in number))
                    self.special_tokens(m)
                    self.chats(m)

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
