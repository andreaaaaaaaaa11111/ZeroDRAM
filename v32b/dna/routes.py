"""routes.py MODEL OUT THREADS NAME...: which experts every token of the texts takes (OUT.NAME.npz: pick [layer, token, 8], share)."""
import os, sys, time
model, out, threads, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
os.environ['ZD_PICKS'] = out + '.bin'
import numpy as np, zerodram as zd
texts = np.load('texts.npz'); L = 40
at = 0
with zd.Model(model, threads, 0, 8e9) as m:
    for k in names:
        ids = texts[k]; t = time.time()
        with m.session(len(ids) + 8) as s: s.append([int(i) for i in ids])
        raw = np.fromfile(out + '.bin', 'i4', offset=at * 4); at += len(raw); i = 0; P = [[] for _ in range(L)]; W = [[] for _ in range(L)]
        while i < len(raw):
            l, n, T = raw[i:i + 3]; i += 3
            P[l].append(raw[i:i + n * T].reshape(n, T)[:, :T - 1].astype('i2')); i += n * T
            W[l].append(raw[i:i + n * T].view('f4').reshape(n, T)[:, :T - 1].astype('f2')); i += n * T
        full = len(ids); keep = [l for l in range(L) if sum(len(x) for x in P[l]) == full]
        np.savez(out + '.' + k + '.npz', layers=np.array(keep), pick=np.stack([np.concatenate(P[l]) for l in keep]), share=np.stack([np.concatenate(W[l]) for l in keep]))
        print(k, len(ids), 'tokens', round(time.time() - t, 1), 's', len(keep), 'layers', flush=True)
os.unlink(out + '.bin')
