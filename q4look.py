"""What the weights of Qwen4-35B-A3B look like, on the CPU. python q4look.py FOLDER [ngram|rest]"""
import json
import math
import sys

import torch
from safetensors import safe_open

folder, part = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'all'
where = json.load(open(f'{folder}/model.safetensors.index.json'))['weight_map']
P = 'model.language_model.'
torch.set_num_threads(8)
torch.set_grad_enabled(False)


def get(name, rows=None):
    with safe_open(f'{folder}/{where[name]}', 'pt') as f:
        s = f.get_slice(name)
        return (s[:] if rows is None else s[rows[0]:rows[1]]).float()


def rate(lam, snr):
    """Bits of a row at which its error is 1/10^(snr/10) of its energy: reverse water filling."""
    want, lo, hi = lam.sum() / 10**(snr / 10), 0., float(lam.max())
    for _ in range(60):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if torch.minimum(lam, torch.tensor(t)).sum() < want else (lo, t)
    return float((.5 * torch.log2(lam / t)).clamp(min=0).sum())


if part in ('all', 'ngram'):
    n = f'{P}layers.1.ple.'
    key, value = get(n + 'key_proj.weight'), get(n + 'value_proj.weight')
    print('key', key.shape, key.std().item(), 'value', value.shape, value.std().item())
    shards = sum('ngram_embedding.shard_' in k for k in where)
    sizes = []
    with safe_open(f'{folder}/{where[n + "ple_embedding.ngram_embedding.shard_0.weight"]}', 'pt') as f:
        each = f.get_slice(n + 'ple_embedding.ngram_embedding.shard_0.weight').get_shape()
    print('shards', shards, 'of', each)
    prime, offset = [], [0]
    x = 10000000 - 1
    while len(prime) < 16:
        x += 1
        if x % 2 and all(x % d for d in range(3, math.isqrt(x) + 1, 2)):
            prime.append(x)
            offset.append(offset[-1] + x)
    print('primes', prime)
    tensor = torch.tensor
    for h in range(16):
        # some rows of this head from three places
        got = []
        for q in (.1, .45, .8):
            at = offset[h] + int(prime[h] * q)
            i, r = divmod(at, each[0])
            r = min(r, each[0] - 40000)
            got.append(get(f'{n}ple_embedding.ngram_embedding.shard_{i}.weight', (r, r + 40000)))
        e = torch.cat(got).double()
        norm = e.pow(2).mean(1).sqrt()
        c = e.T @ e / len(e)
        v = value[:, 128 * h:128 * h + 128].double()
        k = key[:, 128 * h:128 * h + 128].double()
        m = v.T @ v
        ev, u = torch.linalg.eigh(m)
        root = u * ev.clamp(min=0).sqrt()
        lam = torch.linalg.eigvalsh(root.T @ c @ root).clamp(min=1e-30)
        plain = torch.linalg.eigvalsh(c).clamp(min=1e-30)
        qs = torch.quantile(norm[:100000], tensor([.01, .1, .5, .9, .99]).double())
        zero = (norm < 1e-6).double().mean().item()
        # the same with a step for every row: the rate of the average row, sorted into 8 classes by norm
        line = f'head {h}: rms {norm.pow(2).mean().sqrt():.4f} quantiles ' + ' '.join(f'{q:.4f}' for q in qs) + \
            f' zero {zero:.3f} mean {e.mean(0).pow(2).sum().sqrt() / norm.pow(2).mean().sqrt() / 128**.5:.3f}'
        for snr in (6, 10, 14, 18):
            b = rate(lam, snr)
            line += f' | {snr} dB: plain {rate(torch.diag(c), snr) / 128:.2f} klt {rate(plain, snr) / 128:.2f} metric {b / 128:.2f}'
        print(line, flush=True)
        if not h:
            print('spectrum with metric', ' '.join(f'{x:.3g}' for x in (lam.flip(0) / lam.sum())[[0, 1, 3, 7, 15, 31, 63, 95, 127]]))
            print('spectrum plain', ' '.join(f'{x:.3g}' for x in (plain.flip(0) / plain.sum())[[0, 1, 3, 7, 15, 31, 63, 95, 127]]))
            print('kurtosis', (e.pow(4).mean() / e.pow(2).mean()**2).item(), 'after normalising rows',
                  ((e / norm[:, None].clamp(min=1e-9)).pow(4).mean()).item())

if part in ('all', 'rest'):
    names = sorted(k for k in where if k.startswith(P + 'layers.') and 'ngram' not in k)
    shown = set()
    for k in names:
        l = int(k.split('.')[3])
        if l not in (0, 1, 3, 20, 38, 39):
            continue
        t = get(k)
        print(f'{k[len(P):]:70} {str(tuple(t.shape)):20} mean {t.mean():9.4f} rms {t.pow(2).mean().sqrt():9.4f} max {t.abs().max():9.4f}', flush=True)
    for k in where:
        if k.startswith(P) and '.layers.' not in k or k == 'lm_head.weight':
            t = get(k)
            print(f'{k:70} {str(tuple(t.shape)):20} mean {t.mean():9.4f} rms {t.pow(2).mean().sqrt():9.4f} max {t.abs().max():9.4f}', flush=True)
