"""Why does an open server get slower? decay.py PROGRAM FILE MEMORY_MB WAIT ANSWERS: for every answer its speed, the processor time,
the experts read, and the state of the memory of the system."""
import http.client, json, re, socket, subprocess, sys, time
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/next/bench')
from answers import QUESTIONS
MORE = ['What is photosynthesis?', 'Spiegami come funziona un motore diesel.', 'Write a haiku about winter.', 'Who was Marie Curie?',
        'How do I boil an egg?', 'Write a SQL query that finds duplicates.', 'What causes tides?', 'Give me a recipe for pancakes.']
program, path, memory, wait, count = sys.argv[1:]

def system():
    t = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    g = lambda k: int(re.search(re.escape(k) + r':\s+(\d+)', t)[1]) * 16384 / 1e9
    return g('Pages free') + g('Pages speculative'), g('Pages occupied by compressor'), g('Swapouts'), g('Swapins'), g('Decompressions'), g('File-backed pages'), g('Pages wired down'), g('Anonymous pages')

def seconds(pid):
    t = subprocess.run(['ps', '-o', 'time=,rss=', '-p', str(pid)], capture_output=True, text=True).stdout.split()
    m, s = t[0].split(':')[-2:]
    return int(m) * 60 + float(s), int(t[1]) / 1e6

with socket.socket() as s:
    s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
p = subprocess.Popen([program, 'serve', path, '--port', str(port), '--memory', memory], stderr=subprocess.DEVNULL)
try:
    for _ in range(600):
        try: socket.create_connection(('127.0.0.1', port), 1).close(); break
        except OSError: time.sleep(.05)
    time.sleep(float(wait))
    print(f'{memory} MB, {time.strftime("%T")}: tokens/s, processor ms per token, experts read per token, GB resident | system: GB free, compressed, swapped out, in, decompressed since | file-backed, wired, anonymous')
    a, cpu = system(), seconds(p.pid)[0]
    for q in (QUESTIONS + MORE)[:int(count)]:
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
        body = dict(messages=[dict(role='user', content=q)], max_tokens=150, temperature=0, stream=True, stream_options=dict(include_usage=True))
        t = time.time(); c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
        first = last = None; n = 0; more = {}
        for line in c.getresponse():
            if line.startswith(b'data: {'):
                j = json.loads(line[6:])
                if j.get('usage'): n, more = j['usage']['completion_tokens'], j.get('zerodram', {})
                elif j['choices'] and j['choices'][0]['delta'].get('content'):
                    last = time.time(); first = first or last
        b, (now, held) = system(), seconds(p.pid)
        print(f'{(n - 1) / (last - first):5.1f} {(now - cpu) / n * 1000:5.0f} {more.get("experts_read", -1) / n:6.1f} {held:5.2f} | {b[0]:5.2f} {b[1]:5.2f} {b[2] - a[2]:5.2f} {b[3] - a[3]:5.2f} {b[4] - a[4]:5.2f} | {b[5]:5.2f} {b[6]:5.2f} {b[7]:5.2f}', flush=True)
        cpu = now
finally:
    def held():
        t = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
        return sum(int(re.search(re.escape(k) + r':\s+(\d+)', t)[1]) for k in ('Anonymous pages', 'Pages stored in compressor')) * 16384 / 1e9
    t = subprocess.run(['footprint', '-p', str(p.pid)], capture_output=True, text=True).stdout
    m = re.search(r'Footprint: ([\d.]+ \w+)', t)
    x = held()
    p.terminate(); p.wait(); time.sleep(1.5)
    print(f'the server says {m[1] if m else "?"}, but the system has got back {x - held():.2f} GB')
