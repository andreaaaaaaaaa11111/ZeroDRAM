"""python3 fetch.py FROM TO [READERS [START]]: copies one large file with several readers at once (Drive gives each of them
its own speed). START: that many bytes are already there."""
import os
import sys
import threading
import time

source, target = sys.argv[1:3]
readers, start = int(sys.argv[3]) if len(sys.argv) > 3 else 8, int(sys.argv[4]) if len(sys.argv) > 4 else 0
BLOCK, STEP = 256 << 20, 8 << 20
size = os.path.getsize(source)
todo = list(range(start // BLOCK * BLOCK, size, BLOCK))[::-1]
lock, done, begin = threading.Lock(), 0, time.time()
a, b = os.open(source, os.O_RDONLY), os.open(target, os.O_RDWR | os.O_CREAT, 0o644)
os.ftruncate(b, size)


def work():
    global done
    while True:
        with lock:
            if not todo:
                return
            at = todo.pop()
        end = min(size, at + BLOCK)
        while at < end:
            x = os.pread(a, min(STEP, end - at), at)
            assert x
            os.pwrite(b, x, at)
            at += len(x)
            with lock:
                done += len(x)


all_ = [threading.Thread(target=work, daemon=True) for _ in range(readers)]
[t.start() for t in all_]
last = 0
while any(t.is_alive() for t in all_):
    time.sleep(1)
    if time.time() - last > 20:
        last = time.time()
        print(f'{time.strftime("%T")} {done / 1e9:.1f} of {(size - start) / 1e9:.1f} GB, {done / (last - begin) / 1e6:.0f} MB/s', flush=True)
[t.join() for t in all_]
os.fsync(b)
print(f'{time.strftime("%T")} copied, {time.time() - begin:.0f} s', flush=True)
