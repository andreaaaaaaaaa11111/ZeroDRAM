"""walk.py MB FROM TO [POWER]: single tokens of the test conversations with a limit: ms and reads per token."""
import sys, time, numpy as np, zerodram as zd, hashlib
S = __import__('os').environ['S']  # folder with the models and texts
mb, a, b = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); zd.power(sys.argv[4] if len(sys.argv) > 4 else 'full')
t = np.load(S + '/t/oss/chats.npz'); names = ['it_8', 'code_8', 'en_9', 'zh_9', 'math_9'][a:b]
with zd.Model(S + '/t/oss/gpt-oss-20b.zdram', 0, 0, int(mb * 1e6)) as m:
    h = hashlib.sha256(); n = reads = 0; spent = 0.; first = 0.
    for k in names:
        with m.session(256) as s:
            t0 = time.time(); s.append([int(x) for x in t[k][:70]]); first += time.time() - t0; c0 = m.stats(); t0 = time.time()
            for x in t[k][70:200]: y = s.append([int(x)]); h.update(np.asarray(y).tobytes()); n += 1
            spent += time.time() - t0; c1 = m.stats(); reads += c1['experts_read'] - c0['experts_read'] if 'experts_read' in c1 else 0
    if n and len(sys.argv) > 5: print(c1)
print('%s MB: %.1f ms per token, %.1f tokens/s, %.1f reads, prompt %.2f s, digest %s' % (sys.argv[1], 1000 * spent / n, n / spent, reads / n, first / len(names), h.hexdigest()[:12]))
