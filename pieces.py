"""Where do two copies of a large file differ? python3 pieces.py FILE -> one short hash per piece of 1 GiB, and the head as text."""
import hashlib, os, sys
p = sys.argv[1]; n = os.path.getsize(p); size = 1 << 30
from concurrent.futures import ThreadPoolExecutor
def one(i):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        f.seek(i * size); left = min(size, n - i * size)
        while left:
            b = f.read(min(left, 1 << 24)); h.update(b); left -= len(b)
    return h.hexdigest()[:10]
with ThreadPoolExecutor(4) as pool: print(n, *pool.map(one, range((n + size - 1) // size)))
