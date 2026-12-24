# The public large/thoughts.py has to make the same texts as r1texts.py and n8texts.py did.
R=/mnt/local-scratch; cd /content/lab
for m in r1 n8; do (nice python3 thoughts.py /content/texts4.npz $R/$m /content/try-$m.npz > /content/try-$m.log 2>&1) & done; wait
python3 - <<'E'
import numpy as np
for m, old in (('r1', '/content/r1.npz'), ('n8', '/mnt/local-scratch/n8.npz')):
    a, b = np.load(f'/content/try-{m}.npz'), np.load(old)
    print(m, [(k, a[k].shape == b[k].shape and bool((a[k] == b[k]).all())) for k in ('train', 'test', 'names')])
E
