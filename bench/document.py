"""How soon the answer to a question about a long text begins, and how fast it is written.

    document.py OUT.jsonl NAME=MODEL[,MEMORY[,PROGRAM]] ... [--tokens 4096] [--text FILE ...]

MEMORY: limit in MB. A new server gets the text and the question at once. Then another one gets the text first and the question
later, like the page, which lets the model read while somebody still writes. Versions before 3 cannot do that.
first_ms: from the question to the first token of the answer."""
import argparse
import http.client
import json
import os
import time
from pathlib import Path

import zerodram as zd
from common import PROGRAM, append, fields, forget, machine, output
from open import Server

HOME = Path(__file__).resolve().parents[1]
QUESTION = '\n\nWhat is this text about? Answer in five sentences.'


def ask(port, text, words):
    """Tokens of the prompt and of the answer, seconds until the first one and after it."""
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
    body = dict(messages=[dict(role='user', content=text)], max_tokens=words, temperature=0, stream=True,
                stream_options=dict(include_usage=True))
    start = time.perf_counter()
    c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
    first, last, used = None, None, {}
    for line in c.getresponse():
        if not line.startswith(b'data: {'):
            continue
        x = json.loads(line[6:])
        used = x.get('usage') or used
        if x['choices'] and x['choices'][0]['delta'].get('content'):
            last = time.perf_counter()
            first = first or last
    c.close()
    end = time.perf_counter()
    return used['prompt_tokens'], used['completion_tokens'], (first or end) - start, (last or end) - (first or end)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('configs', nargs='+')
    p.add_argument('--tokens', type=int, default=4096)
    p.add_argument('--words', type=int, default=100)
    p.add_argument('--text', nargs='+', default=[HOME / 'docs/architecture.md', HOME / 'docs/format.md'])
    o = p.parse_args()
    about, whole = machine(), '\n'.join(Path(f).read_text() for f in o.text)
    for config in o.configs:
        name, rest = config.split('=', 1)
        path, memory, program = fields(rest, '0', '')[:3]
        with zd.Model(path) as m:
            text = m.decode(m.encode(whole)[:o.tokens])
        version = output(program or PROGRAM, 'version')
        for early in [False, True][:1 + (int(version.split()[-1].split('.')[0]) >= 3)]:
            forget(path)
            s = Server(program, path, ['--memory', memory] * (float(memory) > 0))
            try:
                time.sleep(10)
                before = ask(s.port, text, 0) if early else None
                prompt, tokens, first, rest_ = ask(s.port, text + QUESTION, o.words)
            finally:
                s.close()
            line = dict(about, name=name, limit_mb=float(memory), program=version, text_read_before=early, prompt_tokens=prompt,
                        first_ms=round(first * 1000), tokens=tokens, tokens_per_second=round((tokens - 1) / rest_, 2),
                        **{'reading_ms': round(before[2] * 1000)} if early else {})
            append(o.out, [line])
            print({k: v for k, v in line.items() if k not in about}, flush=True)
            time.sleep(8)


if __name__ == '__main__':
    main()
