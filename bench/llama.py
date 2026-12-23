"""The same prompt and as many tokens with llama-server of llama.cpp, in the units of program.py.

    llama.py OUT.jsonl ROUNDS SERVER NAME=MODEL.gguf[,OPTION ...] ...

SERVER: the program llama-server. OPTION: passed to it, such as -ngl,0,-t,4. Every run starts a new server, all
configurations take turns. process_peak: largest memory of the process as macOS counts it. Pages of a mapped file are
not in it, the same as in program.py without a limit; resident: with them."""
import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from common import append, machine, middle, turns, usage

WORDS = 128


def ask(port, path, **data):
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(data).encode() if data else None,
                               {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=300) as f:
        return json.load(f)


def run(server, model, options):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    ids = np.random.default_rng(1).integers(100, 40000, 1024).tolist()
    p = subprocess.Popen([server, '-m', model, '--host', '127.0.0.1', '--port', str(port), *options],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            try:
                ask(port, '/health')
                break
            except (urllib.error.URLError, ConnectionError):
                if p.poll() is not None:
                    raise SystemExit('the server stopped: ' + ' '.join(options)) from None
                time.sleep(.05)
        same = dict(temperature=0, ignore_eos=True, cache_prompt=False)
        early = ask(port, '/completion', prompt=ids[:32], n_predict=32, **same)['timings']
        late = ask(port, '/completion', prompt=ids, n_predict=WORDS, **same)['timings']
        counted = usage(p.pid)
        return dict(prompt_ms=late['prompt_ms'], token_ms_at_32=early['predicted_per_token_ms'],
                    token_ms_at_1024=late['predicted_per_token_ms'], process_bytes=counted['memory'],
                    process_peak=counted['peak'], resident=counted['resident'])
    finally:
        p.terminate()
        p.wait()


def main(out, rounds, server, *configs):
    text = subprocess.run([server, '--version'], capture_output=True, text=True)
    build = re.search(r'\d{4,}', text.stdout + text.stderr)
    runs, first = {}, dict(machine(), llama_cpp=build[0] if build else '')
    for i in range(int(rounds)):
        for c in turns(list(configs), i):
            name, rest = c.split('=', 1)
            path, *options = rest.split(',')
            start = time.perf_counter()
            runs.setdefault((name, path, ' '.join(options)), []).append(run(server, path, options))
            time.sleep(max(1, time.perf_counter() - start))
    lines = [dict(first, rounds=int(rounds), ended=time.strftime('%H:%M'))]
    for (name, path, options), r in runs.items():
        line = dict(model=name, limit_mb=0., options=options, weights_file=Path(path).stat().st_size)
        for key in r[0]:
            values = [round(x[key], 3) for x in r]
            line[key], line[key + '_range'] = middle(values), [min(values), max(values)]
        lines.append(line)
        print(json.dumps(line), flush=True)
    append(out, lines)


if __name__ == '__main__':
    main(*sys.argv[1:])
