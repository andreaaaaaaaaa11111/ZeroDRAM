"""texts.py MODEL OUT.npz: the test words as tokens of the model, and some of its own answers in its own format of conversations."""
import json, sys, time, numpy as np, zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
N = 256
ASK = dict(chat_it='Spiegami in modo semplice perché il cielo è blu e perché al tramonto diventa rosso.',
           chat_en='Give me a short plan for learning to cook in one month.',
           chat_py='Write a Python function that returns the longest palindromic substring of a string, with a short explanation.',
           chat_math='A train leaves at 9:40 and arrives at 13:05. It stops for 25 minutes in total and covers 310 km. What is its average speed while it moves?')
zd.power('auto')
out = {}
with zd.Model(sys.argv[1], 8, 0, int(8.59e9)) as m:
    for k, v in json.load(open(S + '/t/oss/words.json')).items():
        out[k] = np.array(m.encode(v)[:N]); print(k, len(out[k]), flush=True)
    for k, q in ASK.items():
        ids = m.chat([dict(role='user', content=q)]) if hasattr(m, 'chat') else None
        t = time.time()
        with m.session(1024) as s:
            h = s.append(ids); n = 0; all_ids = list(ids)
            while len(all_ids) < N + 64:
                a, b = m.select(h, 1); i = int(np.array(a).ravel()[0]); all_ids.append(i); n += 1
                h = s.append([i])
        out[k] = np.array(all_ids)
        print(k, len(ids), n, '%.1f tokens/s' % (n / (time.time() - t)), repr(m.decode(all_ids)[-700:]), flush=True)
np.savez(sys.argv[2], **out)
