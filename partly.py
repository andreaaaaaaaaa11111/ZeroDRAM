"""How a model answers of which only a part is on the disk: python partly.py PROGRAM MODEL SHA PART_GB [MEMORY_MB] [MB_PER_SECOND] [TOKENS] [DELAY]
The rest comes from shelf.py on this computer. Folder for the part: PARTLY."""
import http.client, json, os, socket, subprocess, sys, time

program, model, sha, part = sys.argv[1:5]
memory, speed, most, delay = (sys.argv[5:] + ['4000', '6', '60', '.3'][len(sys.argv) - 5:])[:4]
folder = os.environ['PARTLY']
here, name = os.path.dirname(os.path.abspath(__file__)), os.path.basename(model)
QUESTIONS = ['Why is the sky blue? Answer in three sentences.', 'Scrivi una funzione Python che conta le parole di un testo.',
             'What is the difference between a virus and a bacterium?', 'Spiegami in breve come funziona un frigorifero.']


def ports(n):
    s = [socket.socket() for _ in range(n)]
    [x.bind(('127.0.0.1', 0)) for x in s]
    out = [x.getsockname()[1] for x in s]
    [x.close() for x in s]
    return out


def call(port, path, body=None):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=900)
    c.request('POST' if body else 'GET', path, json.dumps(body) if body else None, {'Content-Type': 'application/json'})
    return c.getresponse()


a, b = ports(2)
os.makedirs(folder, exist_ok=True)
listing = os.path.join(folder, 'list.json')
json.dump(dict(models=[dict(id='m', file=name, name=name, bytes=os.path.getsize(model), experts=1, sha256=sha, url=f'http://127.0.0.1:{a}/{name}')]), open(listing, 'w'))
env = dict(os.environ, ZERODRAM_MODELS=listing, ZERODRAM_FOLDER=folder)
fast = subprocess.Popen([sys.executable, here + '/shelf.py', str(a), '0', '0', model])
time.sleep(.5)
t = time.time()
if float(part):
    subprocess.run([program, 'get', 'm', '--disk', str(float(part) * 1000)], env=env, check=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
print(f'part of {part} GB in {time.time() - t:.0f} s', flush=True)
fast.terminate()
fast.wait()
slow = subprocess.Popen([sys.executable, here + '/shelf.py', str(a), speed, delay, model])
p = subprocess.Popen([program, 'serve', os.path.join(folder, name) if float(part) else model, '--port', str(b), '--memory', memory], env=env, stderr=subprocess.DEVNULL)
try:
    for _ in range(600):
        try:
            if json.loads(call(b, '/engine').read())['model']:
                break
        except OSError:
            pass
        time.sleep(.1)
    for q in QUESTIONS:
        before = json.loads(call(a, '/total').read())
        t, first, n, last = time.time(), None, 0, None
        r = call(b, '/v1/chat/completions', dict(messages=[dict(role='user', content=q)], max_tokens=int(most), temperature=0, stream=True))
        for line in r:
            if line.startswith(b'data: {') and json.loads(line[6:])['choices'] and json.loads(line[6:])['choices'][0]['delta'].get('content'):
                last = time.time()
                first = first or last
                n += 1
        after = json.loads(call(a, '/total').read())
        print(f'first {first - t:6.1f} s | {(n - 1) / max(last - first, 1e-9):6.2f} parts/s of {n} | network {(after[1] - before[1]) / 1e6:7.1f} MB, {after[0] - before[0]} requests', flush=True)
finally:
    p.terminate()
    p.wait()
    slow.terminate()
