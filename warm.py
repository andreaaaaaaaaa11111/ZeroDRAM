"""Speed of a server that has been open for some seconds: warm.py PROGRAM FILE MEMORY_MB WAIT [OPTION...]"""
import http.client, json, socket, subprocess, sys, time
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/next/bench')
from answers import QUESTIONS
program, path, memory, wait, *more = sys.argv[1:]
with socket.socket() as s:
    s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
p = subprocess.Popen([program, 'serve', path, '--port', str(port), '--memory', memory, *more], stderr=subprocess.DEVNULL)
try:
    for _ in range(600):
        try: socket.create_connection(('127.0.0.1', port), 1).close(); break
        except OSError: time.sleep(.05)
    time.sleep(float(wait))
    rows = []
    for q in QUESTIONS:
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
        body = dict(messages=[dict(role='user', content=q)], max_tokens=150, temperature=0, stream=True, stream_options=dict(include_usage=True))
        t = time.time(); c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
        r = c.getresponse(); first = last = None; n = 0
        for line in r:
            if line.startswith(b'data: {'):
                j = json.loads(line[6:])
                if j.get('usage'): n = j['usage']['completion_tokens']
                elif j['choices'] and j['choices'][0]['delta'].get('content'):
                    last = time.time(); first = first or last
        rows.append((n, first - t, last - first))
    n, a, b = (sum(x) for x in zip(*rows))
    print(f'{memory} MB, wait {wait}: {(n - len(rows)) / b:.2f} tokens/s, first token {a / len(rows):.2f} s |', ' '.join(f'{(k - 1) / z:.1f}' for k, _, z in rows), flush=True)
finally:
    p.terminate(); p.wait()
