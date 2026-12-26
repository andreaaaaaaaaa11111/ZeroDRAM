import os, sys
sys.path.insert(0, os.environ['TREE'] + '/tests')
import synthetic
to = sys.argv[1]
os.makedirs(to, exist_ok=True)
for i, s in enumerate(synthetic.SHAPES):
    s = dict(s)
    s.pop('dim', None)
    synthetic.large(f'{to}/{i}.zdram', seed=20 + i, **s)
