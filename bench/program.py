"""Speed and memory of the program. Every run is a new process, and all configurations take turns in every round.

    program.py OUT.jsonl ROUNDS MODEL[,MEMORY[,THREADS[,PROGRAM]]] ...

MEMORY: limit in MB, 0 for none. PROGRAM: another build, to compare versions. The result is one JSON line for the machine and one per configuration, with medians and
ranges. With a limit the weights come from the disk, unless the system still has the file in its cache: use a copy that
was never read without a limit, or the numbers show the speed of the cache."""
import sys
import time
from pathlib import Path

from common import append, call, fields, machine, middle, turns, version


def main(out, rounds, *configs):
    runs, first = {}, machine()
    for i in range(int(rounds)):
        for c in turns(list(configs), i):
            path, memory, threads, program = fields(c, '0', '4', '')
            limit = ['--memory', memory] if float(memory) else []
            result = call(program, 'bench', path, '--threads', threads, *limit)
            runs.setdefault((Path(path).stem, memory, threads, program), []).append(result)
            time.sleep(1)
    lines = [dict(first, rounds=int(rounds), ended=time.strftime('%H:%M'))]
    for (model, memory, threads, program), r in runs.items():
        line = dict(model=model, limit_mb=float(memory), threads=int(threads), tier=r[0]['tier'])
        if program:
            line['program'] = version(program)
        for key in r[0]:
            values = [x[key] for x in r]
            if key in ('file', 'tier', 'threads'):
                continue
            if len(set(values)) == 1:
                line[key] = values[0]
            else:
                line[key], line[key + '_range'] = middle(values), [min(values), max(values)]
        lines.append(line)
    append(out, lines)


if __name__ == '__main__':
    main(*sys.argv[1:])
