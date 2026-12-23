"""What the measurements share: the program, the machine, medians with ranges."""
import json
import os
import platform
import statistics
import subprocess
import sys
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
    return out


def version(program):
    return output(program, 'version').split()[-1]


def fields(text, *defaults):
    """The parts of a comma-separated description. Those at the end may be missing."""
    given = text.split(',')
    return given + list(defaults)[len(given) - 1:]


def call(program, *args):
    """Runs a program and returns its JSON."""
    r = subprocess.run([program or PROGRAM, *args, '--json'], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(' '.join(args) + ': ' + r.stderr)
    return json.loads(r.stdout)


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
