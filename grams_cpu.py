"""The whole table of n-grams, coded by the processor while the GPU does something else.

    grams_cpu.py MODEL BOOK.npy OUT.bin [THREADS]"""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np
import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('LARGE', '/content/zd/large'))
import compress  # noqa: E402
if not torch.cuda.is_available():
    compress.dev = 'cpu'
import qwen4  # noqa: E402

model, book, out = sys.argv[1:4]
threads = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count()
subprocess.run(['g++', '-std=c++20', '-O3', '-march=native', '-shared', '-fPIC', f'{here}/grams.cpp', '-o', '/content/grams.so', '-lpthread'],
               check=True)
dll, place = ctypes.CDLL('/content/grams.so'), lambda a: a.ctypes.data_as(ctypes.c_void_p)
g = qwen4.Grams(qwen4.Files(model))
while not os.path.exists(book):
    time.sleep(1)
time.sleep(1)
book, start = np.load(book).astype('f'), time.time()


def rows(a, b):
    x, size = g.read(a, b).contiguous(), g.scales(b - a, a).flatten().contiguous().numpy().astype('f')
    y = np.empty((b - a, 24), 'u1')
    dll.encode(ctypes.c_void_p(x.data_ptr()), place(size), ctypes.c_int64(b - a), place(book), place(y), threads)
    return x, size, y


x, size, y = rows(0, 512)  # the same as the program for GPUs? CUDA_VISIBLE_DEVICES= leaves the GPU alone
z = qwen4.Code(torch.as_tensor(book)).encode((x.float() / torch.as_tensor(size)[:, None]).to(qwen4.dev)).cpu().numpy()
print(f'{(y == z).all(1).mean():.4f} of the rows are the same', flush=True)
with open(out + '.tmp', 'wb') as f:
    for k, a in enumerate(range(0, g.total, 1 << 20)):
        f.write(rows(a, min(g.total, a + (1 << 20)))[2].tobytes())
        if k % 8 == 0:
            print(f'{time.strftime("%T")} {a / 1e6:.0f} of {g.total / 1e6:.0f} million rows, {time.time() - start:.0f} s', flush=True)
os.rename(out + '.tmp', out)
# the rows of the texts, which the GPU has coded: qwen4.py keeps them beside the book
for name in [n for n in os.listdir(os.path.dirname(sys.argv[2]) or '.') if n.startswith(os.path.basename(sys.argv[2]) + '.') and n.endswith('.npy')]:
    ids = np.load(os.environ.get('TEXTS', '/content/q4.npz'))
    count, all_ = int(os.environ.get('ROWS', 896)), np.memmap(out, 'u1', 'r').reshape(-1, 24)
    ids = np.concatenate([ids['train'][:count], ids['test'][:0]]).astype('i8')
    at, there = g.rows(ids).reshape(-1), np.load(os.path.join(os.path.dirname(sys.argv[2]) or '.', name), mmap_mode='r').reshape(-1, 24)
    some = np.random.default_rng(1).integers(0, len(at), 200000)
    print(f'{name}: {(all_[at[some]] == there[some]).all(1).mean():.6f} of 200000 rows of the texts are the same', flush=True)
print(f'done, {time.time() - start:.0f} s', flush=True)
