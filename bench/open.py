"""A server that stays open: how fast it answers the questions of answers.py, one after the other, and how much memory it
really takes.

    open.py OUT.jsonl NAME=MODEL[,MEMORY[,PROGRAM[,OPTION...]]] ... [--questions 8] [--words 150] [--wait 10] [--pause 0] [--busy FILE]

MEMORY: limit in MB, 0 for none. PROGRAM: another build, to compare versions. OPTION: of the program, like --skip,0.1.
Nothing of the file is in the memory of the system when a server starts. process_peak: what the server says about itself.
system_bytes: how much more memory the computer has when the server has ended, and what it had of the file. What a system
says about a process is not enough: a Mac can hold memory for a process without counting it, for example pages of a file.
disk_mb_s: the speed of the disk just before, with pieces as large as experts. All configurations of a model must write
the same texts, except those with other options."""
import argparse
import fcntl
import http.client
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time

from answers import QUESTIONS
from common import PROGRAM, append, cached, fields, forget, machine, middle, output, usage


def held():
    """Memory that programs have, packed or not, but not the copies of files."""
    if sys.platform == 'darwin':
        text = output('vm_stat')
        size = int(re.search(r'page size of (\d+)', text)[1])
        return size * sum(int(re.search(k + r':\s+(\d+)', text)[1]) for k in ('Anonymous pages', 'Pages stored in compressor'))
    with open('/proc/meminfo') as f:
        v = {k: int(x.split()[0]) * 1024 for k, x in (line.split(':') for line in f)}
    return v['AnonPages'] + v['SwapTotal'] - v['SwapFree']


def disk(path, piece=1 << 21, total=1 << 30):
    """MB per second of reads at random places, without the cache of the system."""
    f = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECT', 0))
    if sys.platform == 'darwin':
        fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
    import mmap
    room, size = mmap.mmap(-1, piece), os.fstat(f).st_size - piece
    places = [random.randrange(max(1, size) >> 14) << 14 for _ in range(total // piece)]
    start = time.perf_counter()
    for at in places:
        os.preadv(f, [room], at)
    os.close(f)
    return round(total / (time.perf_counter() - start) / 1e6)


class Server:
    def __init__(self, program, path, options):
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        self.process = subprocess.Popen([program or PROGRAM, 'serve', path, '--port', str(self.port), *options],
                                        stderr=subprocess.DEVNULL)
        for _ in range(1200):
            if self.process.poll() is not None:
                raise SystemExit(f'the server ended: {path} {options}')
            try:
                return socket.create_connection(('127.0.0.1', self.port), 1).close()
            except OSError:
                time.sleep(.05)
        raise SystemExit('the server does not start')

    def ask(self, question, seed, words=150):
        """The text of an answer, its tokens, seconds until the first one and after it, and what the server counted."""
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=600)
        body = dict(messages=[dict(role='user', content=question)], max_tokens=words, seed=seed, stream=True,
                    stream_options=dict(include_usage=True))
        start = time.perf_counter()
        c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
        text, first, last, tokens, counted = '', None, None, 0, {}
        for line in c.getresponse():
            if not line.startswith(b'data: {'):
                continue
            x = json.loads(line[6:])
            if x.get('usage'):
                tokens, counted = x['usage']['completion_tokens'], x.get('zerodram', {})
            elif x['choices'] and (part := x['choices'][0]['delta'].get('content')):
                last = time.perf_counter()
                first = first or last
                text += part
        c.close()
        return text, tokens, first - start, last - first, counted

    def health(self):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        c.request('GET', '/health')
        return json.loads(c.getresponse().read())

    def close(self):
        self.process.terminate()
        self.process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('configs', nargs='+')
    p.add_argument('--questions', type=int, default=len(QUESTIONS))
    p.add_argument('--words', type=int, default=150, help='tokens of an answer')
    p.add_argument('--wait', type=float, default=10)
    p.add_argument('--pause', type=float, default=0, help='seconds between an answer and the next question, as in a chat')
    p.add_argument('--busy', help='meanwhile another program reads this file again and again')
    o = p.parse_args()
    first, texts = machine(), {}
    for config in o.configs:
        name, rest = config.split('=', 1)
        path, memory, program, *more = fields(rest, '0', '')
        forget(path)
        speed = disk(path)
        forget(path)
        before = cached(path)
        s = Server(program, path, ['--memory', memory] * (float(memory) > 0) + more)
        other = subprocess.Popen(['sh', '-c', 'while cat "$0" > /dev/null; do :; done', o.busy], start_new_session=True) if o.busy else None
        try:
            time.sleep(o.wait)
            rows = []
            for i, q in enumerate(QUESTIONS[:o.questions]):
                time.sleep(o.pause if i else 0)
                rows.append(s.ask(q, i, o.words))
            counters, full, state = usage(s.process.pid), held(), s.health()
            full += round(cached(path) * os.path.getsize(path)) if float(memory) > 0 else 0
        finally:
            if other:
                os.killpg(other.pid, signal.SIGKILL)
                other.wait()
            s.close()
        time.sleep(1.5)
        written = [r[0] for r in rows]
        if '--prefer' not in more and texts.setdefault((path, *more), written) != written:
            raise SystemExit('the answers differ: ' + config)
        speeds, starts = [(n - 1) / t for _, n, _, t, _ in rows], [1000 * a for _, _, a, _, _ in rows]
        line = dict(first, name=name, limit_mb=float(memory), options=more, **{'other_program_reads': True} if o.busy else {}, program=output(program or PROGRAM, 'version'),
                    ended=time.strftime('%H:%M'), wait_s=o.wait, **{'pause_s': o.pause} if o.pause else {}, answers=len(rows), tokens=sum(r[1] for r in rows),
                    tokens_per_second=middle(speeds), tokens_per_second_all=[round(x, 2) for x in speeds],
                    first_ms=middle(starts), first_ms_all=[round(x) for x in starts],
                    **{k: sum(r[4][k] for r in rows) for k in ('experts', 'experts_read', 'bytes_read') if k in rows[0][4]},
                    process_peak=state['memory']['process_peak'], process_resident=counters.get('resident'),
                    system_bytes=full - held(),
                    disk_mb_s=speed, in_cache=before)
        append(o.out, [line])
        print({k: line[k] for k in ('name', 'limit_mb', 'tokens_per_second', 'tokens_per_second_all', 'first_ms',
                                    'process_peak', 'system_bytes', 'disk_mb_s')}, flush=True)


if __name__ == '__main__':
    main()
