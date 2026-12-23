python3 - <<'PY'
import numpy as np, torch
R = '/mnt/local-scratch'
S = torch.load(f'{R}/s4.pt', mmap=True)
size = np.stack([np.load(f'{R}/partsC/{i}.npy') for i in range(48)]).astype('f')
uses = np.stack([S['uses', i].numpy() for i in range(48)]).astype('f')
print(size.shape, uses.shape, uses.sum(1)[:3], S.get('N') if hasattr(S, 'get') else None)
r = np.fromfile('/content/routes.bin', 'u1').reshape(48, 16384, 8)
per = (r < 128).sum((1, 2)) / 16384
share = uses / uses.sum(1, keepdims=True) * per[:, None]
np.concatenate([share.ravel(), size.ravel()]).astype('f').tofile('/content/numbers.bin')
PY
g++ -std=c++20 -O3 -march=native -ffast-math prior.cpp -o /content/prior -pthread && /content/prior /content/routes.bin /content/numbers.bin 48 16384 8 128 2>&1 | tee /content/prior.log
