"""quick.py MODEL MEMORY TOKENS TEXT PREFER INSTEAD: time and reads per token, no comparison"""
import os, sys, time
import numpy as np, zerodram as zd
path, memory, count, text, prefer, instead = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
best = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), f'exact.{os.path.basename(text)}.100.npy')
with zd.Model(path, 4, zd.LOCAL, memory * 1e6, prefer=prefer, instead=instead) as m:
    ids = m.encode(open(text).read())[:72 + count]
    with m.session(len(ids)) as s:
        s.append(ids[:48]); 
        for t in ids[48:72]: s.append([t])
        tell = getattr(m.dll, 'zd_tally', None) if os.environ.get('ZD_TALLY') else None
        if tell: tell(b'before')
        a, start = m.stats(), time.perf_counter()
        h = np.stack([s.append([t]) for t in ids[72:]])
        took, b = time.perf_counter() - start, m.stats()
        if tell: tell(b'%d tokens' % count)
    n = len(h); kl = ''
    if os.path.exists(best):
        z = np.load(best)[:n].astype('d'); x = np.concatenate([m.scores(h[i:i + 16]).astype('d') for i in range(0, n, 16)]); x -= x.max(1, keepdims=True); x -= np.log(np.exp(x).sum(1, keepdims=True))
        kl = ', KL %.4f' % (np.exp(z) * (z - x)).sum(1).mean()
    print('%s prefer %g instead %g: %.0f ms per token, %.1f reads, %.0f MB%s' % (os.environ.get('NOTE', ''), prefer, instead, 1000 * took / n, (b['experts_read'] - a['experts_read']) / n, (b['moved'] - a['moved']) / n / 1e6, kl), flush=True)
