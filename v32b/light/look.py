import numpy as np, sys
for p in sys.argv[1:]:
    z = np.load(p, allow_pickle=True)
    print(p.split('/')[-1], {k: (z[k].shape, str(z[k].dtype)) for k in list(z.files)[:40]})
