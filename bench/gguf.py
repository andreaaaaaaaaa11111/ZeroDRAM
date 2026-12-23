"""Loss and divergence of GGUF files in llama.cpp, with the texts and the reference of quality.py.

    gguf.py OUT.jsonl LLAMA BUILD MODEL.gguf TOKENS.npz TYPE ...

LLAMA: source folder of llama.cpp, BUILD: the folder with its libraries. MODEL: a file with F32, F16 or Q8_0 weights. It
is the reference, with floating point activations, and the source of a file for every TYPE (Q4_K_M, ..), which
llama.cpp itself makes in a temporary folder and runs on the processor."""
import ctypes as C
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from common import append, known
from zerodram.teacher import Net, load, logprob


def door(source, build, folder):
    """The library of gguf.cpp, and the numbers of the types."""
    source, build, out = Path(source), Path(build).resolve(), folder / 'gguf.so'
    subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', f'-I{source}/include', f'-I{source}/ggml/include',
                    Path(__file__).with_suffix('.cpp'), f'-L{build}', f'-Wl,-rpath,{build}', '-lllama', '-lggml',
                    '-o', out], check=True)
    lib = C.CDLL(str(out))
    lib.gguf_open.restype = C.c_void_p
    lib.gguf_open.argtypes = C.c_char_p, C.c_int, C.c_int
    lib.gguf_scores.argtypes = C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p
    lib.gguf_close.argtypes = C.c_void_p,
    lib.gguf_quantize.argtypes = C.c_char_p, C.c_char_p, C.c_int
    found = re.findall(r'LLAMA_FTYPE_MOSTLY_(\w+)\s*=\s*(\d+)', (source / 'include/llama.h').read_text())
    return lib, {name: int(n) for name, n in found}


def main(out, source, build, model, tokens, *kinds):
    teacher, sets = load(model), np.load(tokens)
    vocab = len(teacher['table'])
    with tempfile.TemporaryDirectory() as folder:
        lib, types = door(source, build, Path(folder))
        files, open_ones = [], []
        for kind in kinds:
            path = Path(folder) / (kind + '.gguf')
            if lib.gguf_quantize(str(model).encode(), str(path).encode(), types[kind]):
                raise SystemExit('cannot make ' + kind)
            files.append(path.stat().st_size)
            open_ones.append(lib.gguf_open(str(path).encode(), 2048, 6))
            if not open_ones[-1]:
                raise SystemExit('cannot open ' + kind)
        scores = np.empty((256, vocab), 'f')
        for name in sets.files:
            r = []
            for text, first in zip(sets[name], known(sets[name])):
                text = text[text >= 0]
                x, y = text[:-1].astype('i4'), text[1:]
                want, sums = Net(teacher, len(x)).hidden(x[None]), np.zeros((len(kinds), 5))
                sums[:, 4] = len(x) - first
                for i in range(0, len(x), 256):
                    a, label, part = logprob(want[i:i + 256], teacher['table']), y[i:i + 256], x[i:i + 256].copy()
                    n, new = len(part), slice(max(0, first - i), None)
                    a, label = a[new], label[new]
                    at, share = np.arange(len(a)), np.exp(a)
                    sums[:, 1] -= a[at, label].sum()
                    for row, m in zip(sums, open_ones):
                        if lib.gguf_scores(m, part.ctypes.data, n, i, scores.ctypes.data):
                            raise SystemExit('llama.cpp failed')
                        b = scores[:n][new] - scores[:n][new].max(1, keepdims=True)
                        b -= np.log(np.exp(b).sum(1, keepdims=True))
                        row[[0, 2, 3]] += (-b[at, label].sum(), (share * (a - b)).sum(),
                                           (a.argmax(1) == b.argmax(1)).sum())
                r.append(sums)
            r = np.array(r)  # [texts, types, 5]
            count = r[:, 0, 4]
            error = lambda v: round(float(v.std(ddof=1) / len(v)**.5), 4)
            for i, kind in enumerate(kinds):
                loss, base, kl, same, _ = r[:, i].sum(0) / count.sum()
                line = dict(set=name, model='llama.cpp ' + kind, mb=round(files[i] / 1e6, 1), tokens=int(count.sum()),
                            nll=round(loss, 4), dnll=round(loss - base, 4),
                            dnll_se=error((r[:, i, 0] - r[:, i, 1]) / count), kl=round(kl, 4),
                            kl_se=error(r[:, i, 2] / count), top1=round(same, 4))
                print(json.dumps(line), flush=True)
                append(out, [line])
        for m in open_ones:
            lib.gguf_close(m)


if __name__ == '__main__':
    main(*sys.argv[1:])
