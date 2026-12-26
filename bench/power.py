"""How much energy and heat the settings of --power cost: one token after the other for some minutes, with the same text.

    power.py OUT.jsonl MODEL TEXT.txt [--modes cool auto full] [--memory 8590] [--seconds 150] [--rest 120] [--threads 0] [--heat PROGRAM]

The energy is what macOS counts for the processor cores in this process; the memory, the disk and the rest of the computer are
not in it. --heat: a program that prints the temperature of the hottest sensor of the chip, its mean and that of the battery,
made with: clang -O2 -fobjc-arc -framework Foundation -framework IOKit heat.m -o heat"""
import argparse
import os
import subprocess
import time

import zerodram as zd
from common import append, machine, usage

LENGTH, START = 16384, 256  # tokens: at most, and those that are read at once


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('model')
    p.add_argument('text')
    p.add_argument('--modes', nargs='+', default=['cool', 'auto', 'full'])
    p.add_argument('--memory', type=float, default=8590, help='limit in MB')
    p.add_argument('--seconds', type=float, default=150)
    p.add_argument('--every', type=float, default=10)
    p.add_argument('--rest', type=float, default=120, help='seconds without work before each mode')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--heat')
    o = p.parse_args()

    def heat():
        return [float(x) for x in subprocess.run([o.heat], capture_output=True, text=True).stdout.split()[:3]] if o.heat else None

    append(o.out, [machine()])
    with zd.Model(o.model, o.threads or None, 0, int(o.memory * 1e6)) as m:
        ids = m.encode(open(o.text).read())[:LENGTH]
        for mode in o.modes:
            time.sleep(o.rest)
            zd.power(mode)
            s = m.session(len(ids) + 8)
            s.append(ids[:START])
            at, n, slow, lines = START, 0, 0, []
            t0 = t = time.perf_counter()
            j0 = j = usage(os.getpid())['energy_mj']
            while t - t0 < o.seconds and at < len(ids):
                m.select(s.append([ids[at]]))
                at, n, slow = at + 1, n + 1, slow + bool(zd.power())
                now = time.perf_counter()
                if now - t >= o.every:
                    e = usage(os.getpid())['energy_mj']
                    lines.append(dict(seconds=round(now - t0), tokens=round(n / (now - t), 1), watt=round((e - j) / (now - t) / 1e3, 1),
                                      mj=round((e - j) / n), slow=round(slow / n, 2), heat=heat()))
                    t, j, n, slow = time.perf_counter(), usage(os.getpid())['energy_mj'], 0, 0
            spent, used = time.perf_counter() - t0, usage(os.getpid())['energy_mj'] - j0
            row = dict(mode=mode, memory=o.memory, seconds=round(spent), tokens=round((at - START) / spent, 1),
                       watt=round(used / spent / 1e3, 1), mj=round(used / (at - START)), lines=lines)
            append(o.out, [row])
            print(mode, {k: row[k] for k in ('tokens', 'watt', 'mj')}, 'hottest', max(x['heat'][0] for x in lines) if o.heat else '?', flush=True)
            s.close()
        zd.power('full')


if __name__ == '__main__':
    main()
