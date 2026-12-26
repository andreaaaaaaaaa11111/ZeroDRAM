import sys, os, time, numpy as np, subprocess
import zerodram as zd
f = os.environ['S'] + '/t/osb/m.zdram'
ids = np.random.default_rng(0).integers(0, 50000, 400)
for mode in sys.argv[1:] or ['cool', 'auto', 'full']:
    zd.power(mode)
    with zd.Model(f, memory=6 << 30) as m, m.session(600) as s:
        t = time.time(); zd.run([(s, ids[:200])]); first = time.time() - t
        a, b = [], []
        h = s.append(ids[200:201])
        for i in ids[201:400]:
            t = time.time(); h = s.append([i]); a.append(time.time() - t)
            t = time.time(); m.select(h, 8); b.append(time.time() - t)
        a, b = (np.median(x[50:]) * 1e3 for x in (a, b))
        print(f'{mode}: prompt {200 / first:.0f} tokens/s for 4 layers; a token {a:.2f} ms, {a / 4:.2f} per layer, choice {b:.2f} ms; 24 layers: {6 * a:.1f} + {4 * b:.1f} ms = {1000 / (6 * a + 4 * b):.1f} tokens/s', subprocess.run([os.environ['S'] + '/temp'], capture_output=True, text=True).stdout.strip())
