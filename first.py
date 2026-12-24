"""The first answer of a new server that nobody has asked anything for some seconds:
first.py FILE.jsonl WAIT MEMORY_MB NAME=PROGRAM,FILE ...   (three questions, a new process for each; configurations take turns)"""
import http.client, json, socket, subprocess, sys, time
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/next/bench')
from answers import QUESTIONS

def get(port, path):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=60); c.request('GET', path); return json.loads(c.getresponse().read())

def flat(x, out):
    for k, v in x.items():
        flat(v, out) if isinstance(v, dict) else out.setdefault(k, v)
    return out

def one(program, path, memory, wait, question):
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    p = subprocess.Popen([program, 'serve', path, '--port', str(port), '--memory', memory], stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            try: socket.create_connection(('127.0.0.1', port), 1).close(); break
            except OSError: time.sleep(.05)
        time.sleep(wait)
        a = flat(get(port, '/health'), {})
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
        body = dict(messages=[dict(role='user', content=question)], max_tokens=100, temperature=0, stream=True, stream_options=dict(include_usage=True))
        t = time.time(); c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
        first = last = None; n = 0
        for line in c.getresponse():
            if line.startswith(b'data: {'):
                j = json.loads(line[6:])
                if j.get('usage'): n = j['usage']['completion_tokens']
                elif j['choices'] and j['choices'][0]['delta'].get('content'):
                    last = time.time(); first = first or last
        b = flat(get(port, '/health'), {})
        d = lambda k: b.get(k, 0) - a.get(k, 0)
        return dict(tokens=n, first=first - t, rest=last - first, experts=d('experts'), read=d('experts_read'), keys=sorted(b))
    finally:
        p.terminate(); p.wait()

if __name__ == '__main__':
    out, wait, memory, *configs = sys.argv[1:]
    rows = {}
    for q in (0, 5, 7):
        for c in configs if q != 5 else configs[::-1]:
            name, rest = c.split('=', 1)
            program, path = rest.split(',')
            r = one(program, path, memory, float(wait), QUESTIONS[q])
            r.pop('keys')
            rows.setdefault(name, []).append(r)
            open(out, 'a').write(json.dumps(dict(name=name, memory=memory, wait=wait, question=q, **r)) + '\n')
    for name, r in rows.items():
        s = {k: sum(x[k] for x in r) for k in r[0]}
        print(f"{name} {memory} MB: first token {s['first'] / len(r):.2f} s, then {(s['tokens'] - len(r)) / s['rest']:.2f} tokens/s, "
              f"{s['experts'] / s['tokens']:.0f} experts used and {s['read'] / s['tokens']:.0f} read per token", flush=True)
