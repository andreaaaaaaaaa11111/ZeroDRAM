"""Which tokens of Qwen4 have no merge, and how else can they be formed?"""
import base64
import json
import sys

sys.path.insert(0, '/content/zdapp/python')
from zerodram.text import characters  # noqa: E402

P = sys.argv[1] if len(sys.argv) > 1 else '/content/drive/MyDrive/ZeroDRAM/work/q4/small'
d = json.load(open(P + '/tokenizer-compat/tokenizer.json'))
m = d['model']
print({k: v for k, v in m.items() if k not in ('vocab', 'merges')}, d.get('post_processor'), str(d.get('decoder'))[:200])
ranks = {base64.b64decode(a): int(b) for a, b in (x.split() for x in open(P + '/tiktoken.model', 'rb') if x.strip())}
name = characters()
byte = {c: b for c, b in zip(name.values(), name.keys())} if isinstance(name, dict) else {c: b for b, c in enumerate(name)}
byte = {c: b for c, b in byte.items()} if isinstance(next(iter(byte)), str) else {b: c for c, b in byte.items()}
raw = {bytes(byte[c] for c in s): i for s, i in m['vocab'].items()}
print('same tokens', raw == ranks, len(raw), 'singles first', all(len(t) == 1 for t, i in ranks.items() if i < 256))
merges = [tuple(x) if isinstance(x, list) else tuple(x.split(' ')) for x in m['merges']]
made = {a + b for a, b in merges}
order = [m['vocab'][a + b] for a, b in merges]
print('merges in the order of the numbers', order == sorted(order), 'twice', len(order) - len(set(order)))
later = sum(max(m['vocab'][a], m['vocab'][b]) >= m['vocab'][a + b] for a, b in merges)
print('merges with later parts', later)
own = sorted((i, s) for s, i in m['vocab'].items() if s not in made and i >= 256)
print(len(own), 'without a merge')
text = {i: t for t, i in ranks.items()}
splits = {i: [(ranks[text[i][:k]], ranks[text[i][k:]]) for k in range(1, len(text[i])) if text[i][:k] in ranks and text[i][k:] in ranks]
          for i, _ in own}
print('number of splits', sorted(len(x) for x in splits.values()))
for i, _ in own[:60]:
    print(i, text[i].decode('utf-8', 'backslashreplace')[:30], splits[i][:3], end=' | ')
print()
print('special', [(a['id'], a['content'], a['special']) for a in d['added_tokens']])
