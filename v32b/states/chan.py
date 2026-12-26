import os, sys, tempfile, subprocess
sys.path.insert(0, os.environ['TREE'] + '/tests')
import numpy as np, synthetic, zerodram as zd
with tempfile.TemporaryDirectory() as d:
    n = synthetic.harmonic(d + '/m.zdram', np.random.default_rng(1))
    back = {v: k for k, v in n.items()}
    with zd.Model(d + '/m.zdram', 1) as m, m.session(300) as s:
        ids = m.encode('<|start|>assistant<|channel|>analysis<|message|>', special=True).tolist()
        h = s.append(ids)
        out = []
        for _ in range(12):
            i, v = m.select(np.atleast_2d(h), 3)
            out.append((back.get(int(i[0][0]), int(i[0][0])), [round(float(x), 2) for x in v[0]]))
            h = s.append([int(i[0][0])])
        print(out)
        print([ (back.get(int(t), int(t))) for t in m.encode('final')], [back.get(int(t), int(t)) for t in m.encode('assistant')])
    for a in ([], ['--think']):
        r = subprocess.run([os.environ['ZERODRAM_PROGRAM'], 'run', d + '/m.zdram', '--temperature', '0', '--max-tokens', '40', '--json', *a, 'hi'], capture_output=True, text=True)
        print(r.stdout[:600], r.stderr[:300])
