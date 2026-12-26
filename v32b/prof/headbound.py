"""How many rows of the token table can still win after only its first inputs? Bounds by Cauchy and Schwarz."""
import sys, time, numpy as np, zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
z = np.load(S + '/t/dna/texts.npz')
with zd.Model(S + '/t/hab/plain.zdram', 8, 0, int(8.59e9)) as m:
    X = []
    for t in ('it3', 'en4', 'cpp'):
        s = m.session(512); I = [int(i) for i in z[t][:240]]; s.append(I[:120]); X += [np.array(s.append(I[j:j + 6]), np.float32).reshape(1, -1) for j in range(120, 210, 6)]; s.close()
    X = np.concatenate(X); D = X.shape[1]
    print('states', X.shape, 'share of the energy in the first 256, 512, 1024, 1536 inputs:', [round(float((X[:, :c]**2).sum() / (X**2).sum()), 3) for c in (256, 512, 1024, 1536)])
    # squares of the rows of the table, by parts of the inputs
    t = time.time(); V = None; parts = [0, 256, 512, 1024, 1536, 2048]; N = None
    for i in range(0, D, 128):
        e = np.zeros((128, D), np.float32); e[np.arange(128), i + np.arange(128)] = 1
        w = m.scores(e); V = w.shape[1]
        if N is None: N = np.zeros((D // 128, V), np.float64)
        N[i // 128] = np.square(w, dtype=np.float64).sum(0)
    print('table %.1f s' % (time.time() - t))
    full = m.scores(X)
    np.savez(S + '/t/prof/head.npz', X=X, N=N, full=full)
    for c in (512, 1024, 1536):
        Y = X.copy(); Y[:, c:] = 0
        p = m.scores(Y); rest = np.sqrt(N[c // 128:].sum(0)); far = np.sqrt((X[:, c:]**2).sum(1))
        out = []
        for k in (1, 20, 64):
            left = []
            for r in range(len(X)):
                b = rest * far[r]; low = np.partition(p[r] - b, -k)[-k]; left.append(((p[r] + b) >= low).mean())
            out.append('k=%d: median %.4f mean %.4f max %.3f' % (k, np.median(left), np.mean(left), np.max(left)))
        print('after', c, 'inputs, share of the words that remain |', ' | '.join(out), flush=True)
