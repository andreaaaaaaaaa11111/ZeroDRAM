import os, sys, time
sys.path.insert(0, os.environ['TREE'] + '/tests')
from pathlib import Path
import test_gptoss as T
f = Path(os.environ['S']) / 't/osb/model'; f.mkdir(exist_ok=True)
t = time.time(); T.original(f, D=2880, H=64, G=8, E=32, M=2880, L=4, V=50272); print('made in %.0f s' % (time.time() - t))
