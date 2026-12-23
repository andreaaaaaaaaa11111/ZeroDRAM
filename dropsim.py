"""How many experts are read per token if those with a small share are not asked? dropsim.py ROUTES.npz SHARE..."""
import subprocess
import sys

import numpy as np

f = np.load(sys.argv[1])
r, s = f['routes'], f['shares']
subprocess.run('g++ -std=c++20 -O2 /content/lab/policy.cpp -o /content/policy -pthread', shell=True, check=True)
for v in map(float, sys.argv[2:]):
    x = np.where(s >= v, r, 255).astype('u1')
    x.tofile('/content/dropped.bin')
    print(f'== share {v}: {(x < 255).sum(2).mean():.2f} experts per token and layer, {(x < 255).sum() / r.shape[1]:.0f} '
          'per token', flush=True)
    subprocess.run(['/content/policy', '/content/dropped.bin', *map(str, r.shape), '128', '1', 'short'], check=True)
