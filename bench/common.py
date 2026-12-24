"""What the measurements share: the program, the machine, medians with ranges."""
import ctypes as C
import json
import mmap
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import zerodram as zd

PROGRAM = os.environ.get('ZERODRAM_PROGRAM') or str(Path(zd.__file__).with_name('zerodram'))


def output(*args):
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()


def machine():
    """A record of the computer, for the first line of a result."""
    out = dict(date=time.strftime('%Y-%m-%d %H:%M'), system=platform.platform(),
               commit=output('git', '-C', str(Path(__file__).parent), 'rev-parse', '--short', 'HEAD'))
    if sys.platform == 'darwin':
        out.update(cpu=output('sysctl', '-n', 'machdep.cpu.brand_string'), model=output('sysctl', '-n', 'hw.model'),
                   memory=int(output('sysctl', '-n', 'hw.memsize')),
                   low_power=output('sh', '-c', "pmset -g | awk '/lowpowermode/{print $2}'"),
                   power=output('sh', '-c', 'pmset -g batt | head -1'))
    else:
        with open('/proc/cpuinfo') as f:
            names = [x.split(':')[1].strip() for x in f if x.startswith('model name')]
        out.update(cpu=names[0] if names else platform.machine(), threads=os.cpu_count(),
                   memory=os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'),
                   gpu=output('sh', '-c', 'nvidia-smi --query-gpu=name --format=csv,noheader 2>&1'))
    return out


def version(program):
    return output(program, 'version').split()[-1]


def fields(text, *defaults):
    """The parts of a comma-separated description. Those at the end may be missing."""
    given = text.split(',')
    return given + list(defaults)[len(given) - 1:]


def usage(pid):
    """What macOS counted for a process that was not waited for: memory now, at most and with the pages of files, bytes
    from the disk, and the energy of the processor cores in millijoule. The disk, the memory chips and the graphics
    processor are not in the energy."""
    if sys.platform != 'darwin':
        return {}
    b = C.create_string_buffer(1024)
    if C.CDLL(None).proc_pid_rusage(pid, 6, b):
        raise SystemExit('cannot read the counters of the process')
    v = struct.unpack_from('<42Q', b, 16)  # rusage_info_v6 after its first 16 bytes
    return dict(ended=v[9] > 0, memory=v[7], peak=v[28], resident=v[6], disk_read=v[16], energy_mj=round(v[40] / 1e6))


def call(program, *args):
    """Runs a program and returns its JSON with some counters of the system. A pause of the same length follows, because a
    computer without a fan gets slower when it is hot. For others: ZERODRAM_PAUSE=0."""
    start = time.perf_counter()
    with tempfile.TemporaryFile('w+') as errors:
        p = subprocess.Popen([program or PROGRAM, *args, '--json'], stdout=subprocess.PIPE, stderr=errors, text=True)
        text, counted = p.stdout.read(), usage(p.pid)
        while counted and not counted['ended']:
            time.sleep(.002)
            counted = usage(p.pid)
        if p.wait():
            errors.seek(0)
            raise SystemExit(' '.join(args) + ': ' + errors.read())
    if os.environ.get('ZERODRAM_PAUSE') != '0':
        time.sleep(max(1, time.perf_counter() - start))
    return dict(json.loads(text), **{k: counted[k] for k in ('disk_read', 'energy_mj') if k in counted})


def mapped(path, name, *more):
    """Calls a function of the system with the address of a file and its size."""
    libc, n = C.CDLL(None, use_errno=True), os.path.getsize(path)
    libc.mmap.restype = C.c_void_p
    libc.mmap.argtypes = C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_longlong
    libc.mincore.argtypes = C.c_void_p, C.c_size_t, C.c_char_p
    libc.msync.argtypes = C.c_void_p, C.c_size_t, C.c_int
    libc.munmap.argtypes = C.c_void_p, C.c_size_t
    with open(path, 'rb') as f:
        p = libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
    failed = getattr(libc, name)(p, n, *more)
    libc.munmap(p, n)
    if failed:
        raise OSError(C.get_errno(), name)


def cached(path):
    """The share of a file that is in the cache of the system. This does not read the file."""
    pages = C.create_string_buffer(-(-os.path.getsize(path) // mmap.PAGESIZE))
    mapped(path, 'mincore', pages)
    return round(sum(b & 1 for b in pages.raw) / len(pages), 3)


def forget(path):
    """The system drops what it has of a file, so that nothing of an earlier measurement helps the next one."""
    if sys.platform == 'darwin':
        return mapped(path, 'msync', 2)  # MS_INVALIDATE
    with open(path, 'rb') as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def known(texts):
    """How many tokens at the beginning of each text an earlier one has as well. What a model predicts there was already
    counted: all chats start with the same system text, and an error in it would count as often as there are chats."""
    return [max((int((t != s).argmax()) for s in texts[:i]), default=0) for i, t in enumerate(texts)]


def middle(values):
    return round(statistics.median(values), 3)


def turns(items, i):
    """The items in another order for every round, so that slow changes of the machine reach all of them."""
    i %= len(items)
    return items[i:] + items[:i]


def append(path, lines):
    with open(path, 'a') as f:
        for x in lines:
            f.write(json.dumps(x) + '\n')
