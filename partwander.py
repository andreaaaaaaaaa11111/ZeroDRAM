"""wander.cpp with models of which only a part is on the disk, while a small server delivers the rest:
python partwander.py REPOSITORY WANDER STEPS SEED [NAME ...]   (ZERODRAM_PROGRAM, ZERODRAM_LIBRARY: a normal build that makes the files)"""
import os, subprocess, sys
repository, wander, steps, seed = sys.argv[1:5]
sys.path[:0] = [repository + '/tests', repository + '/python']
import test_source

C = test_source.Source
C.setUpClass()
bad = 0
for name, share in ('large', .6), ('deep', .75), ('hybrid', .8):
    if sys.argv[5:] and name not in sys.argv[5:]:
        continue
    for memory in 0, 60000000:
        t = C()
        t.setUp()
        path, part, limit = t.some(name, share)
        test_source.Shelf.asked.clear()
        r = subprocess.run([wander, str(path), seed, steps, '3', '0', str(memory)], capture_output=True, text=True, timeout=900)
        here = test_source.arrived(part)[0]
        out = (r.stdout + r.stderr).strip().splitlines()
        print(name, memory, r.returncode, out[-1][:200] if out else '', f'| {len(test_source.Shelf.asked)} requests, {here} of at most {limit} bytes', flush=True)
        for line in [l for l in out if 'WARNING' in l or 'ERROR' in l or 'runtime error' in l or 'SUMMARY' in l][:6]:
            print('   ', line[:300])
        bad += r.returncode != 0 or here > limit
        t.doCleanups()
C.tearDownClass()
sys.exit(bad)
