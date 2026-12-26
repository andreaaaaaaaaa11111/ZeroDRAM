import re, sys, unicodedata
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
def table(name):
    m = re.search(r'constexpr uint32_t ' + name + r'\[\]=\{\n(.*?)\};', s, re.S)
    v = [int(x) for x in m[1].replace('\n', '').split(',') if x]
    return {c for a, b in zip(v[::2], v[1::2]) for c in range(a, b)}
letter, mark, number = table('LETTER'), table('MARK'), table('NUMBER')
cat = {}
for c in range(0x110000):
    cat.setdefault(unicodedata.category(chr(c)), set()).add(c)
L = set().union(*(cat[k] for k in ('Lu', 'Ll', 'Lt', 'Lm', 'Lo')))
M = set().union(*(cat[k] for k in ('Mn', 'Mc', 'Me')))
N = set().union(*(cat[k] for k in ('Nd', 'Nl', 'No')))
print(unicodedata.unidata_version, 'letters: only in the table', len(letter - L), 'only here', len(L - letter), '| marks', len(mark - M), len(M - mark), '| numbers', len(number - N), len(N - number))
def runs(characters):
    out = []
    for c in sorted(characters):
        if out and out[-1] == c: out[-1] += 1
        else: out += [c, c + 1]
    return out
if len(sys.argv) > 2:
    upper, lower = (cat['Lu'] | cat['Lt']) & letter, cat['Ll'] & letter
    lines = []
    for name, chars in dict(UPPER=upper, LOWER=lower).items():
        r = runs(chars)
        lines.append(f'constexpr uint32_t {name}[]={{')
        lines += [','.join(map(str, r[i:i + 24])) + ',' for i in range(0, len(r), 24)]
        lines.append('};')
        print(name, len(chars), 'characters', len(r) // 2, 'runs')
    at = s.index('constexpr uint32_t NUMBER[]={')
    p.write_text(s[:at] + '\n'.join(lines) + '\n' + s[at:])
