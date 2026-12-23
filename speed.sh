# Whole answers with a file of the 30B model: speed.sh FILE OUT.jsonl cpu|gpu|skip|disk
f=$1; out=$2
export PYTHONPATH=/content/zd2/python ZERODRAM_PAUSE=0
Z=/content/zd2
python3 - $f <<'PY'
import os, sys
f = os.open(sys.argv[1], os.O_RDONLY)
os.fsync(f)
os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)  # the first reads shall come from the disk, too
PY
case $3 in
disk)  # reads of 1.5 MB at random places, three at a time, without the cache of the system
  python3 - $f <<'PY'
import mmap, os, random, sys, threading, time
path, size, n, done = sys.argv[1], 1536 << 10, 600, []
last = os.path.getsize(path) // size - 1
def work(seed):
    f, r, b = os.open(path, os.O_RDONLY | os.O_DIRECT), random.Random(seed), mmap.mmap(-1, size)
    for _ in range(n):
        done.append(os.preadv(f, [b], r.randrange(last) * size))
for threads in 1, 3, 6:
    done.clear()
    start, t = time.time(), [threading.Thread(target=work, args=(i + 10 * threads,)) for i in range(threads)]
    [x.start() for x in t], [x.join() for x in t]
    print(threads, 'threads', round(sum(done) / (time.time() - start) / 1e9, 2), 'GB/s', flush=True)
PY
  exit ;;
cpu) set -- b=$f,8000 b=$f,4000 b=$f,2000 b=$f,1000 b=$f,1 ;;
gpu) set -- b=$f,0,,,--gpu b=$f,0,,,--gpu,--gpu-memory,8000 b=$f,0,,,--gpu,--gpu-memory,4000 b=$f,0,,,--gpu,--gpu-memory,2000 \
            b=$f,4000,,,--gpu,--gpu-memory,4000 b=$f,0 ;;
skip) set -- b=$f,8000,,,--skip,.1 b=$f,4000,,,--skip,.1 b=$f,2000,,,--skip,.1 b=$f,1000,,,--skip,.1 ;;
esac
time python3 $Z/bench/answers.py $out "$@"
tail -n $(($# + 1)) $out | cut -c1-600
