"""count.py MODEL MEMORY THREADS: runs the sample texts of every kind (all but the last two), so that KIND.uses (tests) next to a link to the
model says which experts they take."""
import glob, os, sys, time
import numpy as np, zerodram as zd
model, memory, threads = sys.argv[1], int(float(sys.argv[2]) * 1e9), int(sys.argv[3])
out = sys.argv[4]
os.makedirs(out, exist_ok=True)
zd.power('cool')
for kind in ('it', 'en', 'eu', 'ru', 'zh', 'ar', 'code', 'math'):
    link = f'{out}/{kind}.zdram'
    if os.path.exists(link + '.uses'): continue
    if not os.path.islink(link): os.symlink(model, link)
    t, n = time.time(), 0
    with zd.Model(link, threads, 32, memory) as m:
        for f in sorted(glob.glob(f'{kind}.*.txt'))[-2:]:
            q, a = open(f).read().split('\n\n', 1)
            ids = [int(i) for i in m.chat([dict(role='user', content=q), dict(role='assistant', content=a)])]
            with m.session(1024) as s: s.append(ids[:1000])
            n += len(ids)
    print(kind, n, 'tokens', round(time.time() - t, 1), 's', flush=True)
