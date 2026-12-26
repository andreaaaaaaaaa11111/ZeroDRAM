"""inc.py FOLDER BYTES EXPERTS ..: writes kinds.inc from the .uses files of the kinds. After --merge other lines of the old file stay."""
import os, struct, sys, numpy as np
KIND = ('it', 'en', 'eu', 'ru', 'zh', 'ar', 'code', 'math')
out, lines = sys.argv[1], []
for folder in sys.argv[2:]:
    for k, name in enumerate(KIND):
        p = f'{folder}/{name}.zdram.uses'
        if not os.path.exists(p):
            print('missing', p)
            continue
        b = open(p, 'rb').read()
        magic, size, n, tokens = struct.unpack_from('<8s2qd', b)
        x = np.frombuffer(b, '<f4', n, 32) / tokens
        q = np.where(x > 0, np.rint(5 * np.log2(np.maximum(x, 1e-12))), -999)
        c = np.where(q < 34 - 126, 33, q + 126).astype(int)  # '"' is 34: less than that is '!'
        s = ''.join(chr(v) for v in c).replace('\\', ']')  # no need to escape it; '"' neither, see below
        lines.append('%d %d %d %d ' % (size, k, round(tokens), n) + s)
        y = np.where(c <= 33, 0, 2.**((c - 126) / 5))
        print(name, 'tokens %d, uses per token and layer %.2f -> %.2f, never used %.2f' % (tokens, x.sum() / 40, y.sum() / 40, (x == 0).mean()))
with open(out, 'w') as f:
    for l in lines:
        for i in range(0, len(l), 120):
            f.write('R"~(' + l[i:i + 120] + ')~"\n')
        f.write('"\\n"\n')
    if not lines: f.write('""\n')
