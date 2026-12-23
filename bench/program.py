"""Speed and memory of the program. Every run is a new process, and all configurations take turns in every round.

    program.py OUT.jsonl ROUNDS MODEL[,MEMORY[,THREADS[,PROGRAM]]] ...

MEMORY: limit in MB, 0 for none. THREADS: 0 for the choice of the program. PROGRAM: another build, to compare versions.
The result is one JSON line for the machine and one per configuration, with medians and ranges. With a limit the weights
come from the disk, unless the system still has the file in its cache. `in_cache` is the share that it had before a run,
at most: if it is not 0, use a copy that was never read without a limit."""
import sys
import time
from pathlib import Path

from common import append, cached, call, fields, machine, middle, turns, version


def main(out, rounds, *configs):
    runs, first = {}, machine()
    for i in range(int(rounds)):
        for c in turns(list(configs), i):
            path, memory, threads, program = fields(c, '0', '0', '')
            options = ['--memory', memory] * (float(memory) > 0) + ['--threads', threads] * (int(threads) > 0)
            before = cached(path)
            result = dict(call(program, 'bench', path, *options), in_cache=before)
            runs.setdefault((Path(path).stem, memory, threads, program), []).append(result)
    lines = [dict(first, rounds=int(rounds), ended=time.strftime('%H:%M'))]
    for (model, memory, threads, program), r in runs.items():
        line = dict(model=model, limit_mb=float(memory), threads=r[0]['threads'], tier=r[0]['tier'])
        if program:
            line['program'] = version(program)
        for key in r[0]:
            values = [x[key] for x in r]
            if key in ('file', 'tier', 'threads'):
                continue
            if len(set(values)) == 1 or key == 'in_cache':
                line[key] = max(values)
            else:
                line[key], line[key + '_range'] = middle(values), [min(values), max(values)]
        lines.append(line)
    append(out, lines)


if __name__ == '__main__':
    main(*sys.argv[1:])
