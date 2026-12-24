"""What a model loses if the experts that are missing on the disk are not asked (ZD_LOCAL), compared with its whole file:
python local.py MODEL TEXTS.npz OUT.jsonl TEXTS_PER_KIND NAME=PATH[:GB] ...   The first one is the measure for the others. GB: part.sh
makes such a part of the file first, for which PROGRAM and SHA have to be set."""
import json, os, subprocess, sys, time
import numpy as np
import zerodram as zd

model, texts, out, each = sys.argv[1], np.load(sys.argv[2]), sys.argv[3], int(sys.argv[4])
KIND = ['chat', 'world', 'code', 'math', 'web', 'wiki', 'mmlu', 'think']
ids, kind = texts['ids'], texts['kind']
rows = np.concatenate([np.flatnonzero(kind == k)[-each:] for k in np.unique(kind)])
LONG = 129


def table(m):
    x = np.empty((m.vocab // 32, m.dim // 4, 32, 4), 'i2')
    token, scale = np.empty(m.vocab, '<u4'), np.empty(m.vocab, 'f')
    assert not (m.dll.zd_unfold(m.h, -1, 0, x.ctypes.data) or m.dll.zd_names(m.h, token.ctypes.data, scale.ctypes.data))
    w = np.empty((m.vocab, m.dim), 'f')
    w[token] = x.transpose(0, 2, 1, 3).reshape(m.vocab, m.dim) * scale[:, None]
    return w


def states(path, local):
    with zd.Model(path, 0, zd.DISK | (zd.LOCAL if local else 0), int(5.5e9)) as m:
        h = np.empty((len(rows), LONG - 1, m.dim), 'f')
        for i, r in enumerate(rows):
            with m.session(LONG) as s:
                h[i] = zd.run([(s, ids[r, :LONG - 1])])[0]
        return h


with zd.Model(model, 4) as m:  # without a limit, but only the table is read
    w = table(m)
first = None
for a in sys.argv[5:]:
    name, path = a.split('=')
    path, _, local = path.partition(':')
    if local:
        subprocess.run(['zsh', os.path.dirname(os.path.abspath(__file__)) + '/part.sh', os.environ['PROGRAM'], model, os.environ['SHA'], local], check=True)
        path = os.environ['PARTLY'] + '/' + os.path.basename(path)
    t = time.time()
    h = states(path, local)
    spent = time.time() - t
    if first is None:
        first = h
    for k in np.unique(kind[rows]):
        some = np.flatnonzero(kind[rows] == k)
        nll, kl, same, n = [], 0, 0, 0
        for i in some:
            y = ids[rows[i], 1:LONG]
            good = y >= 0
            p, q = ((x[i][good] @ w.T).astype('f') for x in (first, h))
            p, q = (z - z.max(1, keepdims=True) for z in (p, q))
            p, q = (z - np.log(np.exp(z).sum(1, keepdims=True)) for z in (p, q))
            nll.append(-q[np.arange(len(q)), y[good]].mean())
            kl += (np.exp(p) * (p - q)).sum()
            same += (p.argmax(1) == q.argmax(1)).sum()
            n += good.sum()
        line = dict(name=name, kind=int(k), loss=round(float(np.mean(nll)), 4), kl=round(float(kl / n), 4), same=round(float(same / n), 4), tokens=int(n), seconds=round(spent, 1))
        print(json.dumps(line), flush=True)
        open(out, 'a').write(json.dumps(line) + '\n')
