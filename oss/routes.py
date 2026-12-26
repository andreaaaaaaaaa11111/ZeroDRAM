"""The experts that the original of gpt-oss takes for the 64 conversations, the kinds in turns: routes.bin [layers, tokens, 4] as bytes."""
import sys, time, warnings, numpy as np
S = __import__('os').environ['S']  # folder with the models and texts
sys.path.insert(0, S + '/big/oss/large'); warnings.filterwarnings('ignore')
import gptoss as G
w = G.Weights(S + '/t/hf/oss'); o = G.Original(w)
with np.load(S + '/t/oss/learn.npz') as t: names = sorted(t, key=lambda k: (int(k.split('_')[1]), k)); texts = [t[k] for k in names]
o.run(texts); r = np.stack(o.routes).astype('u1'); r.tofile(S + '/t/oss/routes.bin'); print(names[:9], r.shape)
np.array([len(t) for t in texts], '<i4').tofile(S + '/t/oss/routes.len')
