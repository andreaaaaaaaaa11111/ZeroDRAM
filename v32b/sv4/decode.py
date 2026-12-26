import sys, time
import numpy as np, zerodram as zd
S = '/private/tmp/claude-501/s/054643510231/scratchpad'
ids = np.load(S + '/t/sv4/ids.npy').reshape(64, 1024)
t = time.time()
with zd.Model(S + '/t/four/m/deepseek-v4-flash.zdram', 2, 16, int(4e9)) as m:
    text = [m.decode([int(i) for i in r]) for r in ids]
text = [x if isinstance(x, str) else x.decode('utf8', 'replace') for x in text]
import json
json.dump(text, open(S + '/t/sv4/texts.json', 'w'), ensure_ascii=False)
print('%.1f s' % (time.time() - t))
for i, x in enumerate(text): print(i, repr(x[300:390]))
