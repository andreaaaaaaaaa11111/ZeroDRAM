# group.py run TEXT MEMORY OUT.npy: hidden states of single tokens after a prompt; group.py compare A.npy B.npy ...: quality against A
import os, sys, time
import numpy as np
import zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
OLD = 'MODEL' in os.environ
M = S + '/big/page/models/' + ('qwen3-30b' if OLD else 'qwen4-35b') + '.zdram'
END = '.i32' if OLD else '4.i32'
PROMPT, WARM, STEPS = 256, 40, int(os.environ.get('STEPS', 160))
if sys.argv[1] == 'run':
    ids = np.fromfile(f'{S}/big/try/{sys.argv[2]}{END}', 'i4').astype('i8')
    with zd.Model(M, 8, 0, float(sys.argv[3]), skip=float(os.environ.get('SKIP', 0)), prefer=float(os.environ.get('PREFER', 0))) as m, m.session(PROMPT + WARM + STEPS + 8) as s:
        s.append(ids[:PROMPT]); out = []
        for i in range(PROMPT, PROMPT + WARM): s.append(ids[i:i + 1])
        t = time.time()
        for i in range(PROMPT + WARM, PROMPT + WARM + STEPS): out.append(np.array(s.append(ids[i:i + 1])).reshape(-1))
        print(f'{sys.argv[2]} {sys.argv[4].split("/")[-1]}: {(time.time() - t) * 1e3 / STEPS:.1f} ms a token')
        np.save(sys.argv[4], np.array(out, 'f4'))
else:
    text = sys.argv[2]
    ids = np.fromfile(f'{S}/big/try/{text}{END}', 'i4')[PROMPT + WARM + 1:PROMPT + WARM + STEPS + 1]
    h = [np.load(p) for p in sys.argv[3:]]
    sums = np.zeros((len(h), 3))
    with zd.Model(M, 8, 0, 0) as m:
        for i in range(0, STEPS, 16):
            lp = []
            for x in h:
                z = m.scores(x[i:i + 16]).astype('f8'); z -= z.max(1, keepdims=True)
                lp.append(z - np.log(np.exp(z).sum(1, keepdims=True)))
            a = lp[0]; at = np.arange(len(a))
            for k, b in enumerate(lp): sums[k] += (np.exp(a) * (a - b)).sum(), -b[at, ids[i:i + 16]].sum(), (a.argmax(1) == b.argmax(1)).sum()
    for p, r in zip(sys.argv[3:], sums / STEPS): print(f'{text} {p.split("/")[-1]:18s} divergence {r[0]:.4f}, loss {r[1]:.4f}, same first choice {r[2]:.3f}')
